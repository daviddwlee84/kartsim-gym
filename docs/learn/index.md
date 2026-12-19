# Learn reinforcement learning by racing

Imagine you nudge the steering wheel for a quarter of a second. The car is now off the line shown in the demonstration. **Who decides what happens next?** That question separates playing back commands, learning from examples and learning through rewards.

Start with [one right-hand bend](../guide/first-race.md) if you are new to KartRider. No driving experience is required. The examples use the same simulator and terminology as the [research log](../index.md).

[Follow the research tree](../roadmap.md) to see what has been tried, what was ruled out and what is still open.

## Pick a question

| I want to understand… | Read these methods | Check the evidence |
|---|---|---|
| Why a driver can recover but a recording cannot | [The RL loop](fundamentals.md) → [Replay and search](search.md) | [The 256 ms steering test](../index.md#c61c63-can-the-driver-correct-a-mistake) |
| Why a faster lap can be a worse result | [PPO](ppo.md) → [Rewards](rewards.md) → [Evaluation](evaluation.md) | [Penalty and restart experiments](../research/recovery-experiments.md#pilot-results) |
| Why a better imitator can be a worse driver | [Imitation and distillation](imitation.md) → [DAgger](dagger.md) | [Three paired studies](../research/vision-followup.md#three-paired-t4-studies) |
| What a camera can tell about motion | [Vision](vision.md) → [Memory and previous actions](memory.md) | [Camera ablations](../research/vision-followup.md#matched-camera-ablations) |
| Whether an expert can get a student unstuck | [Recovery](recovery.md) → [Choosing teachers](teachers.md) | [Handoff audit](../research/vision-followup.md#full-handoff-audit-seed-101) |
| Whether learning many tracks helps set a record | [Transfer](transfer.md) → [Search](search.md) → [Evaluation](evaluation.md) | [Proposed transfer study](../research/transfer.md) |
| Why a delayed command can keep turning the kart | [Memory](memory.md) → [Delayed actions](delay.md) | [Queued input echoes at 64 ms](../research/delay-recovery.md) |
| Why individually unhelpful edits can win together | [Local search](search.md) → [Monte Carlo tree search](mcts.md) | [Four edits on stock 1398](../research/tape-tree.md) |

## How the ideas connect

<svg id="learning-loop" viewBox="0 0 620 350" width="100%" role="img" aria-labelledby="loop-title loop-desc" xmlns="http://www.w3.org/2000/svg">
  <title id="loop-title">How a student learns to recover</title>
  <desc id="loop-desc">Rewards train a teacher with PPO. The teacher labels camera students' states. Unassisted evaluation reveals recovery cases to verify and add to training.</desc>
  <defs><marker id="tip" markerWidth="8" markerHeight="8" orient="auto" refX="7" refY="4"><path fill="currentColor" d="M0 0 L8 4 L0 8 Z"/></marker></defs>
  <g fill="none" stroke="currentColor" stroke-width="1.8">
    <rect x="12" y="12" width="228" height="62" rx="12"/><rect x="380" y="12" width="228" height="62" rx="12"/>
    <rect x="12" y="144" width="228" height="62" rx="12"/><rect x="380" y="144" width="228" height="62" rx="12"/>
    <rect x="12" y="276" width="228" height="62" rx="12"/><rect x="380" y="276" width="228" height="62" rx="12"/>
    <g marker-end="url(#tip)">
      <path d="M240 43 H376"/><path d="M494 74 V140"/><path d="M380 175 H244"/>
      <path d="M126 206 V272"/><path d="M240 307 H376"/><path d="M494 276 V210"/>
      <path d="M126 144 V78"/>
    </g>
  </g>
  <g fill="currentColor" text-anchor="middle" font-size="21" font-weight="600">
    <text x="126" y="50">Simulator</text><text x="494" y="50">State teacher</text>
    <text x="126" y="182">Camera student</text><text x="494" y="182">Training data</text>
    <text x="126" y="314">Solo evaluation</text><text x="494" y="314">Recovery audit</text>
    <g font-size="16" font-weight="400">
      <text x="310" y="31">PPO reward</text><text x="310" y="163">Distil</text><text x="310" y="295">Failures</text>
      <text x="140" y="114" text-anchor="start">Acts</text><text x="140" y="246" text-anchor="start">No help</text>
      <text x="480" y="114" text-anchor="end">Labels</text><text x="480" y="246" text-anchor="end">Verified saves</text>
    </g>
  </g>
</svg>

**Reading the loops.** A driver acts on an observation. PPO uses reward and the resulting transition to improve a policy. Distillation instead asks the teacher which actions it prefers. DAgger changes *where* we ask by letting a student visit new states. A recovery audit checks whether the suggested continuation actually works. Evaluate the resulting student without the teacher.

## First lab: one decision, then one controlled mistake

From a checkout of the [source repository](https://github.com/daviddwlee84/kartsim-gym), run `just setup` and `uv run kartsim-gym setup --tracks village_R01`. Save this as `first_step.py` and run `uv run python first_step.py`:

```python
from kartsim_gym import make_eval_env

with make_eval_env(observation_mode="state") as env:
    obs, _ = env.reset(seed=7)
    print(obs.shape, env.action_space)
    for step in range(100):
        steer = 1 if 40 <= step < 48 else 0
        obs, reward, terminated, truncated, info = env.step([steer, 1, 0, 0, 0])
        if terminated or truncated:
            break
    print(step + 1, info["progress"], reward)
```

1. Predict which way the kart turns. The five choices are steering, throttle, drift, boost and Exceed. Eight decisions at 32 ms give 256 ms of left steering.
2. Set `steer = 0` and rerun. Compare progress at the **same step**. The last printed reward describes just one transition, not the whole drive.
3. Replace `state` with `camera_rgb`. The shape should change from `(82,)` to `(54, 96, 3)`. Why should the same commands still yield the same progress? [Check the observation contract](../vision.md#choose-an-input).

**Check your result.** On the pinned simulator, at decision 100 the straight
run reached 159.074 m; the brief left input reached 159.276 m. The latter had
*lower* reward on the very last step (0.09345 vs 0.09397). The two runs took
different paths. For each fixed action sequence, all three observation modes
reported the same final progress. A fraction of a metre at this checkpoint
does not establish a faster finish.

This script never uses `obs` to pick an action. It is an open-loop experiment, not a trained agent. For the next step, [close the loop](fundamentals.md).

## Follow the evidence both ways

Follow a method to a measured result. Then use the experiment's **Related lessons** to find competing explanations. Each lesson has a small exercise; the [research note pattern](../research/note-pattern.md) explains how to add a result without losing its context. Treat negative findings and untested hypotheses differently.
