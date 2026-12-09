"""AION unified training entrypoints wrapping AION-CORE, AXON, RHIZOME, BIOGENESIS, ANTIPODE, and NANOFORGE."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from aion.core.metacontroller import train_aion_trunk_and_metacontroller
from aion.datasets.envs import TRAIN0


def run_training_profile(workspace: str | Path, profile: str = "smoke", seed: int = 7) -> dict[str, Any]:
    import json
    import torch

    root = Path(workspace)
    cfg = json.loads((root / f"configs/{profile}.json").read_text(encoding="utf-8"))
    n_train = int(cfg["train_episodes"])
    epochs = int(cfg["epochs"])
    lambdas = cfg["resource_lambdas"]
    tr_seeds = [TRAIN0 + seed * 1000 + i for i in range(n_train)]
    trunk, val_net, _bandit, rl_pol, stats = train_aion_trunk_and_metacontroller(
        tr_seeds, epochs=epochs, horizon=6, lambdas=lambdas, seed=seed
    )
    ckpt_path = root / f"checkpoints/aion_trained_{profile}_seed{seed}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "profile": profile,
        "seed": seed,
        "trunk_state_dict": trunk.state_dict(),
        "value_net_state_dict": val_net.state_dict(),
        "rl_policy_state_dict": rl_pol.state_dict(),
        "train_stats": stats,
    }, ckpt_path)
    return {"checkpoint": str(ckpt_path.relative_to(root).as_posix()), "profile": profile, "seed": seed, **stats}
