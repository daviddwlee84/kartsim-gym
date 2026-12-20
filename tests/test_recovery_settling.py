"""R38 release boundaries, rescue censoring and observed-pair denominators."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def study(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    import recovery_settling

    return recovery_settling


def counter(steps, *events, short=False):
    return {
        "kart": 0,
        "steps": steps,
        "ticks": steps * 2 - int(short),
        "events": list(events),
        "start": 0,
        "end": len(events),
    }


def test_release_excludes_previous_gains_and_counts_threshold_equality(study):
    trace = [*range(-16, 1), 0.32, *range(1, 16)]
    result = study.measure(trace, 17, counter(len(trace)))
    assert result["wait_ms"] == result["observed_ms"] == 512
    assert result["decisions"] == 16 and result["censor"] is None
    assert study.measure(trace, 17, counter(len(trace), short=True))["wait_ms"] == 496
    late = study.measure(trace, 18, counter(len(trace)))
    assert late["wait_ms"] is None and late["observed_ms"] == 480
    assert late["censor"] == "terminal"


@pytest.mark.parametrize("increment", [0.319, 0, -1])
def test_one_small_or_negative_increment_restarts_streak(study, increment):
    trace = [*range(16), 15 + increment, *range(16, 32)]
    assert study.measure(trace, 1, counter(len(trace)))["wait_ms"] == 32 * 32


@pytest.mark.parametrize("tick, exposure", [(1, 0), (2, 0), (32, 480), (33, 496)])
def test_rescue_before_or_during_confirmation_censors_at_tick_start(study, tick, exposure):
    result = study.measure(range(40), 1, counter(40, tick, 70))
    assert result["wait_ms"] is None and result["censor"] == "rescue"
    assert result["observed_ms"] == exposure and result["events"] == [tick, 70]


def test_later_rescue_is_retained_but_does_not_erase_hit(study):
    result = study.measure(range(18), 1, counter(18, 34))
    assert result["wait_ms"] == 512 and result["events"] == [34]
    assert result["censor"] is None


def test_invalid_or_incomplete_trace_fails_closed(study):
    with pytest.raises(ValueError, match="counter"):
        study.measure(range(18), 1, counter(18, 36))
    with pytest.raises(ValueError, match="progress"):
        study.measure([*range(17), float("nan")], 1, counter(18))
    with pytest.raises(ValueError, match="release"):
        study.measure(range(17), 17, counter(17))


def test_unpaired_waits_are_not_imputed_or_filtered_by_finish(study):
    def arm(wait):
        return {"wait_ms": wait, "strict_finish": False}

    a = [arm(wait) for wait in (512, 544, 512, None, 512)]
    b = [arm(wait) for wait in (576, 512, 544, 512, None)]
    assert study.contrast(a, b) == {
        "paired": 3,
        "earlier": 1,
        "tied": 0,
        "later": 2,
        "median_ms": 32,
    }
    assert study.contrast(a[3:], b[3:])["median_ms"] is None


def test_private_panel_if_present(study):
    if not (study.RUNS / "feedback-duration-r36/summary.json").is_file():
        pytest.skip("requires private R34-R36 archives")
    plan, pairs = study.cases()
    assert len(plan["tracks"]) == 10 and len(pairs) == 24
    assert sum(row["delta_s"] is not None for _, row, _ in pairs) == 11
    for _, row, sources in pairs:
        short, long = (sources[key][1] for key in ("short", "long"))
        assert short["donor"] == long["donor"]
        assert short["track"] == long["track"] == row["track"]
        assert short["status"] == long["status"] == "changed"


def test_original_registration_if_present(study):
    original = study.RUNS / "recovery-settling-r38/plan.json"
    if not original.is_file():
        pytest.skip("requires the interrupted R38 registration")
    digest = "26851d9539d2df02573a4f2815de9e422c6c8f96f5b96b718a6a50c41bfa9657"
    plan = json.loads(study.checked(original, digest))
    parent, pairs = study.cases()
    page = study.ROOT / "docs/research/recovery-settling.md"
    assert plan["protocol"] == page.read_text().partition("\n## Results")[0].rstrip()
    assert plan["reference"] == study.cost.REFERENCE
    assert plan["pin"] == parent["pin"] == study.KARTSIM_COMMIT
    assert plan["actors"] == parent["actors"] and plan["tracks"] == parent["tracks"]
    assert plan["cases"] == [[m, r["track"]] for m, r, _ in pairs]
    assert plan["releases"] == study.RELEASES
    assert (plan["window"], plan["min_m"]) == (study.WINDOW, study.MIN_M)
    assert (plan["cpu_limit"], plan["last_start"]) == (study.LIMIT, study.LAST_START)


def test_restart_only_changes_bundle_source_comment(study):
    old = study.RUNS / "recovery-settling-r38"
    new = study.RUNS / "recovery-settling-r38-resumed"
    if not all((p / "plan.json").is_file() for p in (old, new)):
        pytest.skip("requires both private R38 registrations")
    worker = "workspace/webclone/KartSim-src/client/env-server.mjs"
    before, after = (json.loads((p / "plan.json").read_bytes()) for p in (old, new))
    a = study.checked(old / worker, before.pop("probe"))
    b = study.checked(new / worker, after.pop("probe"))
    assert before == after
    assert b.count(new.name.encode()) == 1
    assert next(line for line in b.splitlines() if new.name.encode() in line).startswith(b"// ")
    assert b.replace(new.name.encode(), old.name.encode()) == a


def test_recorded_panel_if_present(study):
    folder = study.RUNS / "recovery-settling-r38-resumed"
    if not (folder / "summary.json").is_file():
        pytest.skip("requires the recorded R38 run")
    report = json.loads((folder / "summary.json").read_bytes())
    plan = json.loads(study.checked(folder / "plan.json", report["plan_sha256"]))
    page = study.ROOT / "docs/research/recovery-settling.md"
    assert plan["protocol"] == page.read_text().partition("\n## Results")[0].rstrip()
    assert plan["reference"] == study.cost.REFERENCE
    assert (plan["window"], plan["min_m"]) == (16, 0.32)
    assert report["cpu_s"] < plan["cpu_limit"] <= 365
    rows = report["rows"]
    assert [[r["model"], r["track"]] for r in rows] == plan["cases"]
    assert report["stats"] == study.summarize(rows)
    for key, hold in (("short", 256), ("long", 512)):
        for arm in ("donor", "live"):
            s = report["stats"][f"{key}_{arm}"]
            assert s["hits"] + s["rescue_censors"] + s["terminal_censors"] == len(rows)
            line = (
                f"| {hold} | {arm} | {s['hits']} | {s['first_window']} | {s['median_ms']:g} "
                f"| {s['terminal_censors']} | {s['rescue_censors']} | {s['rescued']} "
                f"| {s['strict_finishes']} |"
            )
            assert line in page.read_text().splitlines()
    counts = folder / "workspace/webclone/KartSim-src/client/counts.jsonl"
    counters = [json.loads(line) for line in counts.read_bytes().splitlines()]
    assert len(counters) == 72
    assert sum(c["steps"] for c in counters) == report["steps"] == 237_171
    for i, (result, (model, row, sources)) in enumerate(zip(rows, study.cases()[1], strict=True)):
        assert (result["model"], result["track"]) == (model, row["track"])
        assert result["finish_delta_s"] == row["delta_s"]
        for j, key in enumerate(("short", "long"), 1):
            for arm, offset in (("donor", 0), ("live", j)):
                ref = sources[key][1][arm]
                assert counters[3 * i + offset] == ref["counter"]
                value = result[key][arm]
                assert value["events"] == ref["events"] and value["outcome"] == ref["outcome"]
                assert (value["wait_ms"] is None) == (value["censor"] is not None)
                start = 2 * plan["releases"][key]
                end = ref["counter"]["ticks"]
                stop = ref["events"][0] if ref["events"] else end
                if value["censor"]:
                    assert value["observed_ms"] == max(0, stop - start) * 16
                else:
                    assert value["decisions"] >= 16
                    tick = min(start + 2 * value["decisions"], end)
                    assert tick <= stop and value["wait_ms"] == (tick - start) * 16
                strict = ref["outcome"] == "finished" and not ref["events"]
                assert value["strict_finish"] == strict
