"""Build an isolated rescue-cost worker using the installed first-party observer."""

import shutil
from pathlib import Path

import kartsim_gym
from kartsim_gym.build import Workspace

EXTRA = 0.375


def build(source, compiler, out, tracks, *, kart_check=False):
    ws = Workspace(source.upstream, out / "workspace", source.node_bin)
    ws.client.mkdir(parents=True, exist_ok=False)
    entry = ws.client / (
        "kartsim-gym-kart-check.ts" if kart_check else "kartsim-gym-rescue-signal.ts"
    )
    shutil.copyfile(Path(kartsim_gym.__file__).parent / "_js" / entry.name, entry)
    for name in [
        "kartenv.ts",
        "kartrl.ts",
        "env-server.ts",
        "kart-profiles.json",
        "practiceV1-param.xml",
    ]:
        (ws.client / name).symlink_to(
            ((compiler if name.endswith(".ts") else source).client / name).resolve(strict=True)
        )
    for t in tracks:
        ws.track_file(t).symlink_to(source.track_file(t).resolve(strict=True))
        ws.track_info_file(t).symlink_to(source.track_info_file(t).resolve(strict=True))
    compiler.run(
        "node",
        "esbuild-bench.mjs",
        str(entry),
        str(ws.client / "env-server.mjs"),
        cwd=compiler.client,
    )
    return ws


def dispatch(ws, source, home):
    home.mkdir()
    Workspace.for_upstream(source.upstream, home).root.symlink_to(ws.root, target_is_directory=True)
    server = ws.client / "env-server.mjs"
    training = server.rename(ws.client / "training.mjs")
    (ws.client / "stock.mjs").symlink_to(source.client / "env-server.mjs")
    server.write_text(
        "if (process.argv[6] === 'train') await import('./training.mjs'); else await import('./stock.mjs');\n"
    )
    return training
