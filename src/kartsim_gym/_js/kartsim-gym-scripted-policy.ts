// kartsim-gym scripted driver (MIT, part of kartsim-gym; not KartSim code).
// kartsim-gym stages a copy of KartSim's race-probe sources in the user's workspace and puts this file in
// place of live/live-policy.ts there, so race-probe drives a saved action sequence instead of a network:
// the race, the AI 榜 dual-boost rule and the 指法 recording all stay KartSim's own code.
// The driver JSON carries `actions`: one flat action id (0..95) per decision, as `kartsim-gym evaluate
// --actions` saves them. After the last one the kart holds forward (id 3), like `kartsim-gym replay`.
const FORWARD = 3;

export interface PolicyFile {
  actions: number[];
  [key: string]: unknown;
}

export class Policy {
  readonly choice: number[] = [0, 0, 0, 0, 0];
  private next = 0;

  constructor(readonly file: PolicyFile) {
    if (!Array.isArray(file.actions) || file.actions.some(a => !Number.isInteger(a) || a < 0 || a > 95))
      throw new Error("scripted driver file needs `actions`: flat action ids 0..95");
  }

  act(_obs: Float32Array): number {
    const action = this.file.actions[this.next++];
    return action ?? FORWARD;
  }
}
