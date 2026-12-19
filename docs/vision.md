# From state observations to camera driving

[Research log](index.md) · **Available: state, sensor RGB and a synchronous, synthetic perspective camera.**

The controller selects five discrete action heads every 32 ms. The 82 inputs include privileged information such as future route gates, ray distances, internal kart state and finish context. Some of it is not visible in one image, especially at forks or behind a blind corner. A camera policy need not reconstruct all 82 features to drive.

See [what could generalise from real gameplay pixels](models.md#would-one-image-based-driver-be-easier-to-generalise) before interpreting the results below.

## Choose an input

```python
from kartsim_gym import make_eval_env

with make_eval_env(observation_mode="camera_rgb") as env:
    frame, info = env.reset(seed=7)
    assert frame.shape == (54, 96, 3)
    frame, reward, terminated, truncated, info = env.step([0, 1, 0, 0, 0])
    assert info["decision_id"] == 1 and info["sim_time_ms"] == 32
```

| `observation_mode` | Observation shape | Source | Local steps/s |
|---|---|---|---:|
| `state` | `(82,)` float32 | Kart state, route and sensors | 4,033 |
| `sensor_rgb` | `(96, 96, 3)` uint8 | Diagram of 11 existing road rays | 3,253 |
| `camera_rgb` | `(54, 96, 3)` uint8 | Pinhole camera in the 3D collision scene | 155 |

The common factory uses a single JS simulation per environment, the practice kart,
official start and five action heads. The original `KartSimEnv` and vector API
are unchanged. A short local check on `village_R01` applied 250 forward decisions,
excluding the first 30 from timing. Rewards, end flags and progress agreed on every
step. These rates exclude policy inference and are not a training benchmark.

## Live synthetic camera

The camera is mounted 4 m behind and 2.6 m above the kart, following its body
orientation. It pitches down 13 degrees, with a 90-degree horizontal field of
view. Its mount retracts when blocked. Each pixel samples the nearest collision
surface along its own perspective ray, up to 72 m of projection depth. Sky,
depth-shaded walls and a procedural ground pattern provide visual motion cues.
No observation vector, future gates, control overlays or reward values are painted.

This is a **synthetic camera**, not a capture of the textured web client. There
is no visible kart model, decoration, HUD or smoothed client camera. The policy
must infer motion from successive frames. An 82-input policy cannot consume these
pixels directly. Use `CameraRGBEnv` from `kartsim_gym.camera_rgb` to set `width`
(16–320) and `height` (16–180). `render()` returns the last frame without stepping.

The opt-in JS process advances physics and reads pixels synchronously. It validates
packet order and elapsed simulation time, and preserves the terminal frame until
explicit reset. `env.episode_id` is a session-local counter. The official start
is deterministic, independent of the requested seed. Practice starts, vector
cameras and native C++ camera rendering are not implemented. There is no silent
engine switch. A textured chase view remains future work. See the [first synthetic camera student](research/distillation.md).

## Try synchronous sensor pixels

```python
from kartsim_gym import KartSimEnv
from kartsim_gym.sensor_rgb import SensorRGB

with SensorRGB(KartSimEnv("village_R01"), size=96) as env:
    frame, info = env.reset(seed=7)
    assert frame.shape == (96, 96, 3)  # HWC uint8
    next_frame, reward, terminated, truncated, info = env.step([0, 1, 0, 0, 0])
```

The marker points up. Eleven rays encode current distance, with cyan tips for
non-drop readings and orange for drop flags. A ray can stop at its range limit;
black gaps between rays are unknown, not open road. No pixels come from the game
client. This lossy projection omits speed, input history, gates and finish context.
The wrapper changes the single-environment observation, not `render_mode`, KRL1,
reward or action semantics. Use an image policy, not a state-only checkpoint.
A terminal frame belongs to the just-ended race; call `reset()` for the next frame.

## Synchronise before rendering

`just camera-sync` compares a separate JS pose probe against a standard JS KRL1
process given the same forward-only actions. It is an instrumentation check,
not an RGB provider. In two `village_R01` episodes, 931 packets per episode
matched the reference observations, including the initial and terminal samples.
It checks episode and decision order, finite position/forward/right vectors,
and clock increments (usually 32 ms, possibly 16 ms on the final step). This
checks observation alignment, not pixel accuracy or pose parity across engines.

KRL1 itself has no world pose or camera. A future textured bridge should use **one**
physics authority, update camera history at each actual 16 ms physics tick,
then pair each decision with the renderer's completed frame before allowing
the next input. Pose alone misses velocity, contacts, camera lag and dynamic
scene state. Reset camera history on new episodes, not on every decision;
keep the terminal image separate from auto-reset. The native engine would
need its own synchronised interface; an offline trace cannot substitute for it.

## Start with the chase camera

Train and evaluate with the viewpoint intended for deployment. A third-person view shows the kart's heading and drift relative to the road. Its main risks are camera lag, changing field of view, occlusion and shortcuts from HUD or map labels. A body-fixed camera simplifies camera-to-vehicle geometry, but a third-person player cannot generally supply it. Treat it as an ablation, not a prerequisite. Screen-space steering based on a fixed camera projection will not work unchanged with a swinging camera.

## What to borrow

| Project | Reusable idea | Interface mismatch |
|---|---|---|
| [F1TENTH Gym](https://github.com/f1tenth/f1tenth_gym) | Compare waypoint-following, local planning and RL on a racing task. | Different vehicle dynamics and continuous controls, not a drop-in agent. |
| [Autoware Pure Pursuit](https://autowarefoundation.github.io/autoware_universe/main/control/autoware_pure_pursuit/) | Adaptive lookahead and trajectory tracking. | Requires a reference trajectory and vehicle pose/velocity. Gate centres are not a racing line. Steering commands still need a discrete input adapter. |
| [MetaDrive observations](https://metadrive-simulator.readthedocs.io/en/latest/obs.html) | Compare state, semantic and camera observations, frame stacks and hybrid inputs. | A simulator design reference, not a replacement physics engine. |
| [CARLA Roach](https://github.com/zhejz/carla-roach) and [Learning by Cheating](https://arxiv.org/abs/1912.12294) | Train a privileged expert, then teach a sensor-based policy with imitation and on-policy corrections. | Replace traffic tasks and action targets with racing-specific ones; expert mistakes remain mistakes. |
| [openpilot](https://github.com/commaai/openpilot) | Study camera-based assistance and the separation between perception and control. | Targets supported road vehicles, not drift, item use or time attack. |

## First experiment

1. **Validate timing before training.** Record a simulator tick ID, frame timestamp, control timestamp, teacher logits for each head and the chosen action. An image used for action `t` must show only information available *before* that action. Verify alignment with a known steering transition. Do not infer training labels from an interpolated ghost or a post-decision diagnostic clip. No game assets or video datasets in git.
2. **Test three information budgets.** Compare the state teacher, chase RGB plus explicitly listed speed/navigation cues, and chase RGB only. In the RGB arm, mask input overlays, ghost paths and privileged debug displays. Report HUD and minimap visibility separately. Use a short history of timestamped frames and previous actions to infer motion; test first person only if a comparable source exists.
3. **Distil actions, not only geometry.** Start with a small visual encoder and five categorical heads, matching the teacher's per-head distributions. Optional auxiliary tasks: relative gate direction, drift state and road-edge proximity. Keep a separate geometry-to-controller baseline. For recovery, collect student rollouts and query the teacher on states the student actually reaches. Do not trust teacher labels in known dead ends without verification.
4. **Evaluate in closed loop.** The headless KRL1 server does not stream RGB. A sensor bridge must step, observe and accept controls on a shared simulation clock. A replay-only dataset supports an offline check, not a driving result. Measure execution delay, dropped frames, finish rate, time, unassisted recovery and sensitivity to steering perturbations. Compare against a state teacher with the same input delay. Hold out whole layouts, not adjacent frames. Keep the route, its reverse and close variants in the same split.

A general policy may be a good starting point for track specialists. Verify this separately from the cost of adding vision: keep the observation interface fixed when comparing initialisations.

<!-- related-lessons:begin -->
## Related lessons

- [07 · Camera observations](learn/vision.md)
<!-- related-lessons:end -->
