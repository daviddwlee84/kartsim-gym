"""Optional CPU float32 comparison at target completion, before any PPO update."""

import math
import struct
from dataclasses import dataclass

import torch

record = struct.Struct("<IIf")


@dataclass(frozen=True)
class Targets:
    round: int
    slot_steps: int
    official_events: int
    status: str
    signed: float | None = None
    absolute: float | None = None
    squared: float | None = None
    support: int | None = None
    nonzero: int | None = None


class Diagnostics:
    """One run. Records signify completed targets only. No rates are inferred.

    An event overflow invalidates that round. A retention overflow discards the
    whole series, exposing the first omitted round instead of a partial series.
    """

    def __init__(self, *, event_limit=4096, round_limit=128):
        if any(type(n) is not int or n < 0 for n in (event_limit, round_limit)):
            raise ValueError("limits must be nonnegative integers")
        self.event_limit = event_limit
        self.round_limit = round_limit
        self.records: list[Targets] = []
        self.overflow_at: int | None = None

    def publish(self, item):
        if self.overflow_at is not None:
            return
        if len(self.records) >= self.round_limit:
            self.records.clear()
            self.overflow_at = item.round
            return
        self.records.append(item)


def supported(*xs):
    return all(x.device.type == "cpu" and x.dtype == torch.float32 for x in xs)


class InvalidDiagnostic(Exception):
    pass


class Sparse:
    def __init__(self, sink, round_number):
        self.sink = sink
        self.round_number = round_number
        self.count = 0
        self.error = None
        self.events = bytearray()

    def select(self, t, labels, truncated):
        self.t = t
        self.slots = []
        for i, c in enumerate(labels):
            if c == "official" and truncated[i]:
                self.count += 1
                if self.count > self.sink.event_limit:
                    self.error = "event_limit"
                    self.events.clear()
                    self.slots.clear()
                elif self.error is None:
                    self.slots.append(i)

    def capture(self, scaled):
        if self.error is not None:
            return
        if not supported(scaled):
            self.error = "unsupported"
            return
        for i in self.slots:
            self.events.extend(record.pack(self.t, i, scaled[i].item()))

    def finish(self, args, rew, done, val, last, adv, ret):
        meta = (self.round_number, rew.numel(), self.count)
        if self.error or not supported(rew, done, val, last, adv, ret):
            self.sink.publish(Targets(*meta, self.error or "unsupported"))
            return
        try:
            result = sparse(args, rew, done, val, last, adv, ret, self.events)
        except InvalidDiagnostic as exc:
            self.sink.publish(Targets(*meta, str(exc)))
            return
        status = "no_events" if not self.count else ("changed" if result[4] else "zero_diff")
        self.sink.publish(Targets(*meta, status, *result))


def finite(*xs):
    if not all(torch.isfinite(x).all().item() for x in xs):
        raise InvalidDiagnostic("nonfinite")


@torch.no_grad()
def sparse(a, rew, done, val, last, adv, ret, events, inspect=None):
    T, B = rew.shape
    g = rew.new_zeros(B)
    live = torch.zeros_like(g, dtype=torch.bool)
    pos = len(events)
    s = u = w = 0.0
    n = m = 0
    finite(last)
    for t in reversed(range(T)):
        r = rew[t].clone()
        alive = 1 - done[t]
        live &= alive.bool()
        while pos:
            k, i, before = record.unpack_from(events, pos - record.size)
            if k < t:
                break
            assert k == t and done[t, i] == 1 and not live[i]
            r[i] = before
            live[i] = True
            pos -= record.size
        next_value = last if t == T - 1 else val[t + 1]
        finite(rew[t], done[t], val[t], adv[t], ret[t], r)
        delta = r + a.gamma * next_value * alive - val[t]
        g = delta + a.gamma * a.lam * alive * g
        d = g - adv[t]
        finite(g, g + val[t], d)
        assert not ((d != 0) & ~live).any()
        if inspect is not None:
            inspect(t, g, d, live)
        z = d.double()
        s += z.sum().item()
        u += z.abs().sum().item()
        w += (z * z).sum().item()
        n += live.sum().item()
        m += d.count_nonzero().item()
        if not all(map(math.isfinite, (s, u, w))):
            raise InvalidDiagnostic("nonfinite")
    assert pos == 0
    return [s, u, w, n, m]
