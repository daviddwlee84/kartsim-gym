// Local playback adapter for the pinned recorder's driver interface. The
// shared solver, timing, input recorder and viewer format stay upstream.
type Tape = { masks: number[]; repeat: number };
const buttons = ['up', 'down', 'left', 'right', 'drift', 'boost', 'exceed'];

export class Policy {
  constructor(readonly file: Tape) {
    if (file.repeat !== 2 || !Array.isArray(file.masks)) throw Error('invalid seat tape');
  }
}

export class Driver {
  private tick = 0;
  constructor(private policy: Policy) {}

  beforeTick() {
    const mask = this.policy.file.masks[Math.floor(this.tick++ / 2)];
    if (!Number.isInteger(mask) || mask < 0 || mask >= 128) throw Error('invalid or exhausted seat tape');
    return Object.fromEntries(buttons.map((button, bit) => [button, Boolean(mask & (1 << bit))]));
  }

  afterTick() {}
}
