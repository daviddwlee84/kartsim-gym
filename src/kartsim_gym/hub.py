"""Share checkpoints on the Hugging Face Hub (needs the ``hub`` extra).

A model repository holds one KartSim-format checkpoint (``best.pt``, from
:mod:`kartsim_gym.baselines.ppo`), optionally an SB3 ``model.zip`` + ``vecnormalize.pkl``,
an ``eval.json``, the training run's ``manifest.json`` (provenance, hashes only) and a
model card that shows the manifest's key fields. No game resource is ever uploaded.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kartsim_gym._upstream import KARTSIM_COMMIT

DEFAULT_REPO = "daviddwlee84/kartsim-ppo-village_R01"


def _seconds(value: float | None) -> str:
    return f"{value:.3f} s" if value else "-"


def card_provenance(folder: Path) -> dict[str, Any] | None:
    """:func:`kartsim_gym.manifest.provenance` of ``folder/manifest.json``, if there is one."""
    from kartsim_gym import manifest

    path = Path(folder) / manifest.FILENAME
    return manifest.provenance(manifest.load(path)) if path.is_file() else None


def _provenance_rows(prov: dict[str, Any]) -> str:
    def code(value: Any) -> str:
        return f"`{value}`" if value not in (None, "", []) else "-"

    pinned, checkout = prov.get("kartsim_pinned_commit"), prov.get("kartsim_checkout_commit")
    kartsim = code(checkout) + ("" if checkout == pinned else f" (pin {code(pinned)})")
    rows = [
        (
            "kartsim-gym",
            f"{code(prov.get('kartsim_gym_version'))} {code(prov.get('kartsim_gym_commit'))}",
        ),
        ("KartSim commit (checked out)", kartsim),
        ("Engine", ", ".join(prov.get("engines") or []) or "-"),
        ("Decision interval", f"{prov.get('decision_ms')} ms (repeat {prov.get('action_repeat')})"),
        ("Training envs", f"{prov.get('workers')} processes x {prov.get('envs_per_worker')} races"),
        ("Chain", " -> ".join(prov.get("presets") or []) or "-"),
        (
            "KRL1 header",
            f"obs {prov.get('obs_dim')}, actions {prov.get('n_actions')}, lap {prov.get('lap_length_m')} m",
        ),
        ("Track `.1s` sha256", code(prov.get("track_1s_sha256"))),
    ]
    if prov.get("decisions"):
        rows.append(
            (
                "Trained on",
                f"{prov['decisions']:,} decisions, {prov.get('simulated_s', 0) / 3600:.1f} h simulated, "
                f"{prov.get('wall_clock_s', 0) / 60:.1f} min wall-clock",
            )
        )
    return "\n".join(f"| {name} | {value} |" for name, value in rows)


def model_card(
    repo_id: str,
    track: str,
    evaluation: dict[str, Any],
    notes: str | None = "",
    provenance: dict[str, Any] | None = None,
) -> str:
    """The README.md; ``provenance`` (from a ``manifest.json``) replaces the static version rows."""
    if provenance:
        version_rows = _provenance_rows(provenance)
        manifest_note = "\n\n`manifest.json` records the full run: env-server argv, seeds, host, and sha256 of every game file used.\n"
    else:
        version_rows = (
            f"| KartSim commit | `{KARTSIM_COMMIT}` |\n| Decision interval | 32 ms (repeat 2) |"
        )
        manifest_note = ""
    det = evaluation.get("deterministic_s")
    rate = evaluation.get("finish_rate")
    races = evaluation.get("races")
    return f"""---
library_name: pytorch
tags:
- reinforcement-learning
- gymnasium
- kartsim
- kartrider
- ppo
---

# {repo_id.split("/")[-1]}

PPO policy for the **{track}** time attack in [KartSim](https://github.com/kbl13350/KartSim), trained with
[kartsim-gym](https://github.com/daviddwlee84/kartsim-gym).

| | |
|---|---|
| Track | `{track}` (practice kart, solo, CN speed standard) |
| Deterministic race | {f"{det:.3f} s" if det else "did not finish"} |
| Finish rate ({races or "?"} races: 1 deterministic + sampled) | {f"{rate:.0%}" if rate is not None else "-"} |
| Sampled races: best / P50 / P95 | {_seconds(evaluation.get("best_s"))} / {_seconds(evaluation.get("p50_s"))} / {_seconds(evaluation.get("p95_s"))} |
| Observation / actions | 82 state features / heads `[4, 3, 2, 2, 2]` (96 flat ids) |
{version_rows}{manifest_note}

The checkpoint uses KartSim's own format (`{{"policy", "heads", "state", "args"}}`), so it also loads in
KartSim's `train.py --race` and its training panel.

```python
import kartsim_gym
from kartsim_gym.hub import download
from kartsim_gym.baselines.ppo import load
from kartsim_gym.evaluate import race
from kartsim_gym import runtime

policy, _ = load(download("{repo_id}"))
print(race(policy.as_policy(), runtime.workspace(("{track}",)), "{track}"))
```

{notes or ""}

## Not affiliated

KartSim is a community reconstruction of KartRider; this model is a research artifact trained in that
simulator. It contains no game resources. KartRider is a trademark of its owners.
"""


def push(
    folder: Path,
    repo_id: str = DEFAULT_REPO,
    *,
    track: str = "village_R01",
    evaluation: dict[str, Any] | None = None,
    private: bool = False,
    notes: str | None = "",
) -> str:
    """Upload every file in ``folder`` (``manifest.json`` included) plus a generated README.md."""
    from huggingface_hub import HfApi

    folder = Path(folder)
    evaluation = evaluation or json.loads((folder / "eval.json").read_text("utf-8"))
    card = model_card(repo_id, track, evaluation, notes, card_provenance(folder))
    (folder / "README.md").write_text(card, "utf-8")
    api = HfApi()
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        repo_type="model",
        commit_message="kartsim-gym checkpoint",
    )
    return f"https://huggingface.co/{repo_id}"


def download(
    repo_id: str = DEFAULT_REPO, filename: str = "best.pt", revision: str | None = None
) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id, filename, revision=revision))
