"""AION Intelligence Observatory Local HTTP + JSON Backend (Section 22 & Section 29).

Provides live, 100% genuine model execution, state-cloned counterfactual rollouts, live training,
quantisation/C99/WASM verification, compact generative decoding, metric-tree pointer copying,
AXIOM exact neuro-symbolic reasoning, and machine-readable evidence dashboard delivery.
"""
from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import copy
import json
import mimetypes
from pathlib import Path
import subprocess
import threading
import time
from typing import Any
import urllib.parse
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

from aion.axiom.exact_hybrid import (
    CompiledNeuralRegisterGraph,
    exact_constraint_table_solver,
    exact_unit_chain_interpreter,
)
from aion.biogenesis.connectome import (
    AdaptiveLIFConnectomeSimulator,
    build_drosophila_28pop_motif,
    maslov_sneppen_directed_shuffle,
)
from aion.core.metacontroller import (
    INTERVENTION_CATALOG,
    AionBaseTrunk,
    AionCoreAgent,
    InterventionValueNetwork,
    train_aion_trunk_and_metacontroller,
)
from aion.datasets.envs import TRAIN0, VAL0, AionAdaptiveWorld, PicoGridWorld
from aion.nanoforge.generators import (
    CompactConditionalSPADEGenerator,
    CompactSignVAE,
    export_neural_heightfield_obj_and_gltf,
    generate_synthetic_sign_dataset,
)
from aion.nexus.evidence import sanitize_public_paths, sha256_file
from aion.nexus.resources import get_process_memory_bytes
from aion.rhizome.metric_tree_lm import RhizomeLanguageAndCopyModel
from aion.streamx.pico_container import PicoNumpyAgent, export_pico_v2
from distributed.twin_lab import probe_worker_hardware


ACTION_NAMES = ("NORTH", "SOUTH", "WEST", "EAST", "SAFE_HOLD")


class ObservatoryState:
    """Thread-safe container holding live trained models and active embodied session."""

    def __init__(self, workspace: str | Path) -> None:
        self.root = Path(workspace).resolve()
        self.lock = threading.Lock()
        self.trunk: AionBaseTrunk | None = None
        self.val_net: InterventionValueNetwork | None = None
        self.checkpoint_source: str = "unloaded"
        self.env: AionAdaptiveWorld | None = None
        self.agent: AionCoreAgent | None = None
        self.last_obs: np.ndarray | None = None
        self.history: list[dict[str, Any]] = []

        self.vae: CompactSignVAE | None = None
        self.spade: CompactConditionalSPADEGenerator | None = None
        self.rhizome_vocab: list[str] = []
        self.rhizome_model: RhizomeLanguageAndCopyModel | None = None
        self.axiom_graph = CompiledNeuralRegisterGraph()

    def ensure_core_loaded(self) -> None:
        if self.trunk is not None and self.val_net is not None:
            return
        trunk = AionBaseTrunk()
        val_net = InterventionValueNetwork()
        ckpt_candidates = [
            self.root / "checkpoints/aion_core_e01_confirmatory.pt",
            self.root / "checkpoints/aion_core_e01_pilot.pt",
            self.root / "checkpoints/aion_core_e01_smoke.pt",
        ]
        loaded = False
        for ck in ckpt_candidates:
            if ck.exists():
                blob = torch.load(ck, map_location="cpu", weights_only=True)
                trunk.load_state_dict(blob["trunk_state_dict"])
                val_net.load_state_dict(blob["value_net_state_dict"])
                self.checkpoint_source = f"checkpoints/{ck.name}"
                loaded = True
                break
        if not loaded:
            tr_seeds = [TRAIN0 + i for i in range(48)]
            trunk, val_net, _, _, _ = train_aion_trunk_and_metacontroller(
                tr_seeds, epochs=4, horizon=4, seed=17
            )
            self.checkpoint_source = "live_bootstrap_trained_48ep"
        trunk.eval()
        val_net.eval()
        self.trunk = trunk
        self.val_net = val_net

    def ensure_generative_loaded(self) -> None:
        if self.vae is not None and self.spade is not None:
            return
        torch.manual_seed(7301)
        vae = CompactSignVAE(latent_dim=4, hidden_dim=64, pixels=320)
        vae_ckpt = self.root / "checkpoints/nanoforge_sign_vae.pt"
        if vae_ckpt.exists():
            vae.load_state_dict(torch.load(vae_ckpt, map_location="cpu", weights_only=True))
        else:
            data = torch.from_numpy(generate_synthetic_sign_dataset(384, seed=7301))
            opt = torch.optim.AdamW(vae.parameters(), lr=6e-3)
            vae.train()
            for _ in range(32):
                rec, mu, lv = vae(data)
                bce = F.binary_cross_entropy(rec, data)
                kl = -0.5 * torch.mean(1.0 + lv - mu.pow(2) - lv.exp())
                loss = bce + 0.004 * kl
                opt.zero_grad()
                loss.backward()
                opt.step()
        vae.eval()
        self.vae = vae

        spade = CompactConditionalSPADEGenerator(num_organs=5, num_species=6, num_palettes=4)
        spade_ckpt = self.root / "checkpoints/nanoforge_spade.pt"
        if spade_ckpt.exists():
            spade.load_state_dict(torch.load(spade_ckpt, map_location="cpu", weights_only=True))
        else:
            # Fast supervised anatomy-palette training on 6x4 creature templates
            opt_s = torch.optim.AdamW(spade.parameters(), lr=8e-3)
            yy, xx = np.mgrid[0:16, 0:16]
            mask_np = np.zeros((1, 5, 16, 16), dtype=np.float32)
            mask_np[0, 0] = (((xx - 8) ** 2 + (yy - 9) ** 2) > 22).astype(np.float32)
            mask_np[0, 1] = (((xx - 8) ** 2 + (yy - 9) ** 2) <= 22).astype(np.float32)
            mask_np[0, 2] = (((xx - 8) ** 2 + (yy - 4) ** 2) <= 7).astype(np.float32)
            mask_np[0, 3] = ((np.abs(xx - 8) >= 4) & (np.abs(yy - 9) <= 2)).astype(np.float32)
            mask_np[0, 4] = ((yy == 4) & ((xx == 6) | (xx == 10))).astype(np.float32)
            m_t = torch.from_numpy(np.repeat(mask_np, 24, axis=0))
            sp_ids = torch.tensor([i % 6 for i in range(24)], dtype=torch.long)
            pa_ids = torch.tensor([(i // 6) % 4 for i in range(24)], dtype=torch.long)
            palettes = torch.tensor(
                [
                    [[0.12, 0.55, 0.85], [0.92, 0.65, 0.20]],
                    [[0.18, 0.72, 0.42], [0.85, 0.25, 0.38]],
                    [[0.62, 0.32, 0.85], [0.22, 0.88, 0.78]],
                    [[0.85, 0.44, 0.16], [0.96, 0.88, 0.30]],
                ],
                dtype=torch.float32,
            )
            tgt = torch.zeros((24, 3, 16, 16), dtype=torch.float32)
            for b in range(24):
                c_body = palettes[int(pa_ids[b]), 0].view(3, 1, 1)
                c_acc = palettes[int(pa_ids[b]), 1].view(3, 1, 1)
                sp_shift = 0.08 * float(int(sp_ids[b]) - 2.5)
                tgt[b] = torch.clamp(
                    0.07 * m_t[b, 0:1]
                    + (c_body + sp_shift) * (m_t[b, 1:2] + 0.85 * m_t[b, 2:3])
                    + c_acc * (m_t[b, 3:4] + 1.15 * m_t[b, 4:5]),
                    0.0,
                    1.0,
                )
            spade.train()
            for _ in range(36):
                out = spade(m_t, sp_ids, pa_ids)
                loss = F.l1_loss(out, tgt)
                opt_s.zero_grad()
                loss.backward()
                opt_s.step()
        spade.eval()
        self.spade = spade

    def ensure_rhizome_loaded(self) -> None:
        if self.rhizome_model is not None:
            return
        vocab = [
            "<pad>", "<bos>", "entity", "is", "located", "in", "holds", "colour", "code", "query", "->",
            "alpha", "beta", "gamma", "delta", "crimson", "cobalt", "emerald", "amber",
            "sector7", "vault3", "spire9", "nexus4", "xylophone42", "quasar88", "zephyr19", "mycelium77",
            "aurum51", "krypton63", "solaris05", "lyra34",
        ]
        self.rhizome_vocab = vocab
        tok2id = {w: i for i, w in enumerate(vocab)}
        torch.manual_seed(6101)
        model = RhizomeLanguageAndCopyModel(
            vocab_size=len(vocab), n_trees=12, geometry="three_ray", use_copy_pointer=True, max_seq_len=32
        )
        # Train on associative key-value retrieval with novel token copying:
        # <bos> entity E holds code V1 entity E2 is in V2 query E -> V1
        rng = np.random.default_rng(6101)
        ents = ["alpha", "beta", "gamma", "delta", "xylophone42", "quasar88", "zephyr19", "mycelium77"]
        vals = ["crimson", "cobalt", "emerald", "amber", "sector7", "vault3", "spire9", "nexus4", "aurum51", "krypton63", "solaris05", "lyra34"]
        seqs = []
        targets = []
        for _ in range(320):
            e1, e2 = rng.choice(ents, size=2, replace=False)
            v1, v2 = rng.choice(vals, size=2, replace=False)
            if rng.integers(0, 2) == 0:
                q_e, ans = e1, v1
            else:
                q_e, ans = e2, v2
            words = ["<bos>", "entity", str(e1), "holds", "code", str(v1), "entity", str(e2), "holds", "code", str(v2), "query", str(q_e), "->"]
            seqs.append([tok2id[w] for w in words])
            targets.append(tok2id[str(ans)])
        X = torch.tensor(seqs, dtype=torch.long)
        Y = torch.tensor(targets, dtype=torch.long)
        opt = torch.optim.AdamW(model.parameters(), lr=9e-3)
        model.train()
        for _ in range(55):
            probs, _ = model.forward_probs(X)
            log_p = torch.log(probs[:, -1, :].clamp_min(1e-9))
            loss = F.nll_loss(log_p, Y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        self.rhizome_model = model

    def reset_env(
        self,
        seed: int = 40005,
        regime: str = "mixed_corruption",
        noise_p: float | None = None,
        dropout_p: float | None = None,
        lag: int | None = None,
        mac_budget: int = 160_000,
    ) -> dict[str, Any]:
        self.ensure_core_loaded()
        assert self.trunk is not None and self.val_net is not None
        env = AionAdaptiveWorld(int(seed), regime=regime)
        if noise_p is not None:
            env.noise_p = float(np.clip(noise_p, 0.0, 0.5))
        if dropout_p is not None:
            env.dropout_p = float(np.clip(dropout_p, 0.0, 0.8))
        if lag is not None:
            env.max_lag = int(np.clip(lag, 0, 2))
            env.fixed_lag = int(np.clip(lag, 0, 2))
        agent = AionCoreAgent(
            self.trunk,
            self.val_net,
            policy_mode="learned_value",
            episode_mac_budget=int(mac_budget),
            enable_tree_search=True,
        )
        agent.reset()
        self.env = env
        self.agent = agent
        self.last_obs = env.obs()
        self.history = []
        return self._serialize_env_state(chosen_arms=[], action=None, reward=0.0)

    def step_env(self, force_arm: int | None = None) -> dict[str, Any]:
        if self.env is None or self.agent is None or self.last_obs is None:
            self.reset_env()
        assert self.env is not None and self.agent is not None and self.last_obs is not None
        if self.env.done:
            return self._serialize_env_state(chosen_arms=[], action=None, reward=0.0)

        obs = self.last_obs
        act = self.agent.act(self.env, obs, force_arm=force_arm)
        last_log = self.agent.intervention_trace[-1] if self.agent.intervention_trace else {"arms": [0]}
        rew = float(self.env.step(act))
        self.last_obs = self.env.obs() if not self.env.done else obs
        snap = self._serialize_env_state(chosen_arms=last_log.get("arms", [0]), action=int(act), reward=rew)
        self.history.append({
            "t": self.env.t,
            "pos": list(self.env.pos),
            "action": ACTION_NAMES[int(act)],
            "arms": last_log.get("arms", [0]),
            "arm_names": [INTERVENTION_CATALOG[i].name for i in last_log.get("arms", [0])],
            "reward": round(rew, 4),
            "macs_spent": self.agent.extra_macs_spent,
        })
        snap["history"] = self.history[-24:]
        return snap

    def _serialize_env_state(
        self,
        chosen_arms: list[int],
        action: int | None,
        reward: float,
    ) -> dict[str, Any]:
        assert self.env is not None and self.agent is not None and self.last_obs is not None
        obs = self.last_obs
        obs_san = np.where(obs < -0.5, 0.0, obs).astype(np.float32)
        with torch.no_grad():
            base_logits = self.agent.trunk.quantised_base_head_logits(self.agent.h, use_residual=False)[0].numpy()
        s_feat = self.agent.extract_metacontrol_features(obs, base_logits)
        V, du, std = self.agent.compute_utility_vector(s_feat)
        grid = []
        for r in range(self.env.size):
            row = []
            for c in range(self.env.size):
                if (r, c) == self.env.pos:
                    cell = "agent"
                elif self.env.walls[r, c]:
                    cell = "wall"
                elif (r, c) in self.env.res:
                    cell = "resource"
                elif (r, c) in self.env.hazards:
                    cell = "hazard"
                else:
                    cell = "empty"
                row.append(cell)
            grid.append(row)
        return {
            "seed": self.env.seed,
            "regime": self.env.regime,
            "step": self.env.t,
            "max_steps": self.env.max_steps,
            "done": self.env.done,
            "success": self.env.success,
            "pos": list(self.env.pos),
            "collected": self.env.collected,
            "total_resources": self.env.n_res,
            "hazard_hits": self.env.hazard_hits,
            "total_reward": round(float(self.env.total_reward), 4),
            "last_reward": round(float(reward), 4),
            "last_action": None if action is None else ACTION_NAMES[action],
            "chosen_arms": chosen_arms,
            "chosen_arm_names": [INTERVENTION_CATALOG[i].name for i in chosen_arms],
            "noise_p": self.env.noise_p,
            "dropout_p": self.env.dropout_p,
            "sensory_lag": self.env.fixed_lag,
            "frame_dropped": bool(np.all(obs[:50] < -0.5)),
            "grid": grid,
            "ego_visual_walls_5x5": obs[:25].reshape(5, 5).round(2).tolist(),
            "ego_visual_items_5x5": obs[25:50].reshape(5, 5).round(2).tolist(),
            "sentinel_posterior": [round(float(p), 4) for p in self.agent.sentinel.posterior],
            "sentinel_hypotheses": list(self.agent.sentinel.HYPOTHESIS_NAMES),
            "utility_table": [
                {
                    "idx": spec.idx,
                    "name": spec.name,
                    "pred_dU": round(float(du[spec.idx]), 4),
                    "net_V": round(float(V[spec.idx]), 4),
                    "uncertainty_std": round(float(std[spec.idx]), 4),
                    "extra_macs": spec.extra_macs,
                    "extra_mem_bytes": spec.extra_mem_bytes,
                }
                for spec in INTERVENTION_CATALOG
            ],
            "extra_macs_spent": self.agent.extra_macs_spent,
            "episode_mac_budget": self.agent.episode_mac_budget,
            "gru_hidden_preview": [round(float(x), 4) for x in self.agent.h[0, :16].detach().numpy()],
            "history": self.history[-24:],
        }

    def run_counterfactual_microscope(self, arms: list[int], horizon: int = 6) -> dict[str, Any]:
        if self.env is None or self.agent is None or self.last_obs is None or self.env.done:
            self.reset_env()
        assert self.env is not None and self.agent is not None
        horizon = int(np.clip(horizon, 1, 12))
        candidates = [int(a) for a in arms if 0 <= int(a) < len(INTERVENTION_CATALOG)]
        if 0 not in candidates:
            candidates = [0] + candidates

        env_base = self.env.clone()
        # Branches own their trace and resource accountant as well as their hidden state.
        branches = []

        for arm in candidates:
            ec = env_base.clone()
            branch_agent = copy.deepcopy(self.agent)
            mac_before = branch_agent.extra_macs_spent
            mem_before = branch_agent.peak_extra_mem
            traj = [list(ec.pos)]
            actions = []
            cum_r = 0.0
            disc = 1.0
            for step_k in range(horizon):
                if ec.done:
                    break
                o_k = ec.obs()
                use_arm = arm if (step_k == 0 or arm in (1, 3, 6, 7, 8, 9, 10, 12, 13)) else 0
                a_k = branch_agent.act(ec, o_k, force_arm=use_arm)
                r_k = float(ec.step(a_k))
                cum_r += disc * r_k
                disc *= 0.94
                traj.append(list(ec.pos))
                actions.append(ACTION_NAMES[int(a_k)])
            d_macs = branch_agent.extra_macs_spent - mac_before
            d_mem = max(0, branch_agent.peak_extra_mem - mem_before, INTERVENTION_CATALOG[arm].extra_mem_bytes)
            branches.append({
                "arm": arm,
                "name": INTERVENTION_CATALOG[arm].name,
                "description": INTERVENTION_CATALOG[arm].description,
                "discounted_return": round(cum_r, 4),
                "final_collected": ec.collected,
                "hazard_hits": ec.hazard_hits,
                "extra_macs": int(d_macs),
                "extra_mem_bytes": int(d_mem),
                "trajectory": traj,
                "actions": actions,
            })

        base_ret = branches[0]["discounted_return"]
        for b in branches:
            b["delta_U_vs_arm0"] = round(b["discounted_return"] - base_ret, 4)
        return {
            "cloned_from_step": self.env.t,
            "cloned_pos": list(self.env.pos),
            "horizon": horizon,
            "branches": branches,
        }

    def export_vae_int8_json(self) -> dict[str, Any]:
        """Export actual trained CompactSignVAE row-scaled INT8 decoder weights for offline JS TypedArray decoding."""
        self.ensure_generative_loaded()
        assert self.vae is not None
        w = self.vae.dec_w.weight.detach().cpu().numpy().astype(np.float32)  # (64, 4)
        b = self.vae.dec_w.bias.detach().cpu().numpy().astype(np.float32)    # (64,)
        v = self.vae.dec_v.weight.detach().cpu().numpy().astype(np.float32)  # (320, 64)
        c = self.vae.dec_v.bias.detach().cpu().numpy().astype(np.float32)    # (320,)

        sw = np.maximum(np.max(np.abs(w), axis=1), 1e-8) / 127.0
        qw = np.clip(np.rint(w / sw[:, None]), -127, 127).astype(np.int8)
        sv = np.maximum(np.max(np.abs(v), axis=1), 1e-8) / 127.0
        qv = np.clip(np.rint(v / sv[:, None]), -127, 127).astype(np.int8)
        return {
            "architecture": "4->64->320_row_int8",
            "latent_dim": 4,
            "hidden_dim": 64,
            "width": 20,
            "height": 16,
            "qw": qw.ravel().tolist(),
            "sw": [round(float(x), 7) for x in sw],
            "b": [round(float(x), 6) for x in b],
            "qv": qv.ravel().tolist(),
            "sv": [round(float(x), 7) for x in sv],
            "c": [round(float(x), 6) for x in c],
        }


def _collect_all_evidence(root: Path) -> dict[str, Any]:
    ev_dir = root / "evidence"
    receipts: dict[str, Any] = {}
    if ev_dir.exists():
        for p in sorted(ev_dir.glob("*.json")):
            try:
                receipts[p.stem] = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
    research: dict[str, Any] = {}
    for name in ("dependency_graph", "preregistration", "novelty_matrix"):
        rp = root / f"research/{name}.json"
        if rp.exists():
            research[name] = json.loads(rp.read_text(encoding="utf-8"))
    return sanitize_public_paths({
        "receipts": receipts,
        "research": research,
        "interventions": [
            {
                "idx": s.idx,
                "name": s.name,
                "extra_macs": s.extra_macs,
                "extra_mem_bytes": s.extra_mem_bytes,
                "description": s.description,
            }
            for s in INTERVENTION_CATALOG
        ],
    })


def make_handler(obs_state: ObservatoryState) -> type[BaseHTTPRequestHandler]:
    root = obs_state.root

    class ObservatoryHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # Quiet deterministic CLI/test output

        def _send_json(self, payload: Any, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _send_file(self, path: Path) -> None:
            if not path.exists() or not path.is_file():
                self._send_json({"error": f"Not found: {path.name}"}, status=404)
                return
            ctype, _ = mimetypes.guess_type(str(path))
            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            raw = self.rfile.read(length).decode("utf-8")
            return json.loads(raw) if raw.strip() else {}

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            route = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if route in ("/", "/index.html"):
                self._send_file(root / "applications/observatory/index.html")
                return
            if route in ("/embodied_lab", "/embodied_lab/", "/embodied_lab/index.html"):
                self._send_file(root / "applications/embodied_lab/index.html")
                return
            if route in ("/generative_studio", "/generative_studio/", "/generative_studio/index.html"):
                self._send_file(root / "applications/generative_studio/index.html")
                return
            if route in ("/language_lab", "/language_lab/", "/language_lab/index.html"):
                self._send_file(root / "applications/language_lab/index.html")
                return

            if route == "/api/status":
                with obs_state.lock:
                    obs_state.ensure_core_loaded()
                    mem = get_process_memory_bytes()
                    hw = probe_worker_hardware(root)
                    self._send_json(sanitize_public_paths({
                        "status": "online",
                        "project": "SONAPSE-SUPERMIX-AION",
                        "checkpoint_source": obs_state.checkpoint_source,
                        "hardware": hw,
                        "process_memory": mem,
                    }))
                return

            if route == "/api/evidence":
                self._send_json(_collect_all_evidence(root))
                return

            if route == "/api/vae_weights":
                with obs_state.lock:
                    self._send_json(obs_state.export_vae_int8_json())
                return

            if route == "/api/connectome":
                stim_idx = int(qs.get("stim_pop", ["-1"])[0])
                stim_val = float(qs.get("stim_drive", ["1.5"])[0])
                lesion = float(qs.get("lesion", ["0.0"])[0])
                seed = int(qs.get("seed", ["42"])[0])
                pops, adj = build_drosophila_28pop_motif()
                sim = AdaptiveLIFConnectomeSimulator(adj)
                if lesion > 0.0:
                    sim.apply_synaptic_lesion(fraction=min(0.9, lesion), seed=seed)
                if 0 <= stim_idx < len(pops):
                    sim.set_optogenetics(stim_idx, stim_val)
                bio_ep = sim.run_foraging_episode(seed=seed, steps=70)
                ms_adj = maslov_sneppen_directed_shuffle(adj, seed=seed + 100)
                null_ep = AdaptiveLIFConnectomeSimulator(ms_adj).run_foraging_episode(seed=seed, steps=70)
                edges = [
                    {"src": int(s), "dst": int(d), "weight": round(float(adj[d, s]), 4)}
                    for d in range(adj.shape[0])
                    for s in range(adj.shape[1])
                    if abs(float(adj[d, s])) > 1e-6
                ]
                self._send_json({
                    "disclaimer": "Reduced 28-population educational Drosophila LIF circuit motif (not full 139,255-neuron FlyWire).",
                    "populations": pops,
                    "edges": edges,
                    "biological_episode": bio_ep,
                    "maslov_sneppen_null_episode": null_ep,
                })
                return

            if route.startswith("/exports/"):
                rel = route.lstrip("/")
                target = (root / rel).resolve()
                if str(target).startswith(str((root / "exports").resolve())) and target.exists():
                    self._send_file(target)
                    return

            self._send_json({"error": f"Unknown route {route}"}, status=404)

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            route = parsed.path
            body = self._read_json_body()

            if route == "/api/env/reset":
                with obs_state.lock:
                    res = obs_state.reset_env(
                        seed=int(body.get("seed", 40005)),
                        regime=str(body.get("regime", "mixed_corruption")),
                        noise_p=body.get("noise_p"),
                        dropout_p=body.get("dropout_p"),
                        lag=body.get("lag"),
                        mac_budget=int(body.get("mac_budget", 160_000)),
                    )
                    self._send_json(res)
                return

            if route == "/api/env/step":
                with obs_state.lock:
                    fa = body.get("force_arm")
                    res = obs_state.step_env(force_arm=None if fa is None else int(fa))
                    self._send_json(res)
                return

            if route == "/api/counterfactual":
                with obs_state.lock:
                    arms = body.get("arms", [0, 1, 2, 3, 5, 6, 10, 11])
                    horizon = int(body.get("horizon", 6))
                    res = obs_state.run_counterfactual_microscope(arms=arms, horizon=horizon)
                    self._send_json(res)
                return

            if route == "/api/train":
                task = str(body.get("task", "e01_metacontrol"))
                epochs = int(np.clip(int(body.get("epochs", 5)), 1, 25))
                lr = float(np.clip(float(body.get("lr", 0.006)), 1e-4, 0.05))
                t0 = time.perf_counter()
                if task == "sign_vae":
                    data = torch.from_numpy(generate_synthetic_sign_dataset(320, seed=7310))
                    val_d = torch.from_numpy(generate_synthetic_sign_dataset(64, seed=7311))
                    m = CompactSignVAE()
                    opt = torch.optim.AdamW(m.parameters(), lr=lr)
                    losses = []
                    for _ in range(epochs):
                        m.train()
                        rec, mu, lv = m(data)
                        loss = F.binary_cross_entropy(rec, data) - 0.002 * torch.mean(1.0 + lv - mu.pow(2) - lv.exp())
                        opt.zero_grad(); loss.backward(); opt.step()
                        losses.append(round(float(loss.item()), 5))
                    m.eval()
                    with torch.no_grad():
                        vrec, _, _ = m(val_d)
                        val_metric = round(float(F.binary_cross_entropy(vrec, val_d).item()), 5)
                    ck = root / "checkpoints/observatory_workbench_vae.pt"
                    ck.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(m.state_dict(), ck)
                    with obs_state.lock:
                        obs_state.vae = m
                    self._send_json({
                        "task": "CompactSignVAE (4->64->320)",
                        "epochs": epochs,
                        "lr": lr,
                        "loss_curve": losses,
                        "val_metric_name": "holdout_BCE",
                        "val_metric": val_metric,
                        "wall_seconds": round(time.perf_counter() - t0, 3),
                        "checkpoint": "checkpoints/observatory_workbench_vae.pt",
                        "sha256": sha256_file(ck),
                    })
                    return

                # Default: live E01 trunk + counterfactual metacontroller training
                n_eps = int(np.clip(int(body.get("episodes", 40)), 16, 120))
                tr_seeds = [TRAIN0 + 500 + i for i in range(n_eps)]
                trunk, val_net, _, _, stats = train_aion_trunk_and_metacontroller(
                    tr_seeds, epochs=epochs, horizon=4, seed=91
                )
                # Measure actual holdout accuracy on 24 validation worlds
                ag = AionCoreAgent(trunk, val_net, policy_mode="learned_value")
                wins = 0
                for vs in range(VAL0, VAL0 + 24):
                    ev = AionAdaptiveWorld(vs, regime="mixed_corruption")
                    ag.reset()
                    while not ev.done:
                        ev.step(ag.act(ev, ev.obs()))
                    wins += int(ev.success)
                ck = root / "checkpoints/observatory_workbench_core.pt"
                ck.parent.mkdir(parents=True, exist_ok=True)
                torch.save({"trunk_state_dict": trunk.state_dict(), "value_net_state_dict": val_net.state_dict()}, ck)
                with obs_state.lock:
                    obs_state.trunk = trunk
                    obs_state.val_net = val_net
                    obs_state.checkpoint_source = "checkpoints/observatory_workbench_core.pt"
                self._send_json({
                    "task": "AION-CORE Trunk + Counterfactual Value Net",
                    "epochs": epochs,
                    "episodes": n_eps,
                    "loss_curve": stats.get("trunk_loss_history", [stats.get("final_value_mse", 0.0)]),
                    "val_metric_name": "val_mixed_corruption_success",
                    "val_metric": round(wins / 24.0, 4),
                    "counterfactual_samples": stats.get("counterfactual_states_probed", 0),
                    "wall_seconds": round(time.perf_counter() - t0, 3),
                    "checkpoint": "checkpoints/observatory_workbench_core.pt",
                    "sha256": sha256_file(ck),
                })
                return

            if route == "/api/compress":
                bits = int(body.get("bits", 4))
                if bits not in (2, 3, 4, 8, 16):
                    bits = 4
                scale_mode = str(body.get("scale_mode", "row"))
                if scale_mode not in ('row', 'matrix'):
                    self._send_json({'error': 'scale_mode must be row or matrix'}, status=400)
                    return
                src_pico = root / "models/upstream_baselines/ascent_core28_5k.pico"
                ref_agent = PicoNumpyAgent(src_pico)
                out_dir = root / "exports/workbench"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_pic2 = out_dir / f"probe_core28_int{bits}_{scale_mode}.pic2"

                tensors = {k: v.copy() for k, v in ref_agent.t.items()}
                if scale_mode == "matrix" and bits <= 8:
                    # Apply true matrix-wise uniform quantisation distortion before PIC2 packing
                    qmax = (1 << (bits - 1)) - 1
                    qmin = -(1 << (bits - 1))
                    for k in ("w_ih", "w_hh", "head_w"):
                        arr = tensors[k]
                        sc = max(float(np.max(np.abs(arr))), 1e-8) / max(1, qmax)
                        tensors[k] = (np.clip(np.rint(arr / sc), qmin, qmax) * sc).astype(np.float32)

                export_pico_v2(out_pic2, 55, 28, 4, tensors, default_weight_bits=bits, default_bias_bits=16)
                q_agent = PicoNumpyAgent(out_pic2)
                q_closed_loop = PicoNumpyAgent(out_pic2)

                matches = 0
                total_steps = 0
                max_err = 0.0
                wins_ref = 0
                wins_q = 0
                t0 = time.perf_counter()
                for s in range(VAL0, VAL0 + 32):
                    e_ref = PicoGridWorld(s)
                    e_q = PicoGridWorld(s)
                    ref_agent.reset(1)
                    q_agent.reset(1)
                    q_closed_loop.reset(1)
                    while not e_ref.done:
                        o_r = e_ref.obs()
                        l_r = ref_agent.step_logits(o_r)
                        a_r = int(np.argmax(l_r))
                        l_q = q_agent.step_logits(o_r)
                        a_q = int(np.argmax(l_q))
                        if a_r == a_q:
                            matches += 1
                        total_steps += 1
                        max_err = max(max_err, float(np.max(np.abs(l_r - l_q))))
                        e_ref.step(a_r)
                    while not e_q.done:
                        e_q.step(int(q_closed_loop.step(e_q.obs())))
                    wins_ref += int(e_ref.success)
                    wins_q += int(e_q.success)
                py_us = ((time.perf_counter() - t0) * 1e6) / max(1, total_steps)

                c99_info: dict[str, Any] = {"available": False}
                c99_bin = root / "runtimes/windows/aion_pico_cli.exe"
                if c99_bin.exists():
                    proc = subprocess.run(
                        [str(c99_bin), "bench", str(out_pic2), "64"],
                        capture_output=True,
                        text=True,
                        timeout=10,
                        check=False,
                    )
                    if proc.returncode == 0 and proc.stdout.strip():
                        try:
                            c99_info = {"available": True, **json.loads(proc.stdout.strip())}
                        except Exception:
                            c99_info = {"available": False}

                self._send_json(sanitize_public_paths({
                    "artifact": f"exports/workbench/{out_pic2.name}",
                    "bits": bits,
                    "scale_mode": scale_mode,
                    "serialized_package_bytes": out_pic2.stat().st_size,
                    "s4_mmap_weight_heap_bytes": None,
                    "mutable_agent_state_bytes": (28 + 3 * 28) * 4,
                    "greedy_action_parity": round(matches / max(1, total_steps), 4),
                    "max_logit_abs_error": round(max_err, 6),
                    "ref_clean_success_32ep": round(wins_ref / 32.0, 4),
                    "quant_clean_success_32ep": round(wins_q / 32.0, 4),
                    "python_step_us": round(py_us, 2),
                    "c99_runtime": c99_info,
                    "sha256": sha256_file(out_pic2),
                }))
                return

            if route == "/api/generate":
                with obs_state.lock:
                    obs_state.ensure_generative_loaded()
                    assert obs_state.vae is not None and obs_state.spade is not None
                    z_vals = body.get("z", [0.8, -0.6, 1.1, 0.2])[:4]
                    while len(z_vals) < 4:
                        z_vals.append(0.0)
                    z_t = torch.tensor([z_vals], dtype=torch.float32)
                    with torch.no_grad():
                        vae_fp32 = obs_state.vae.decode(z_t)[0].numpy()

                    # Compare live row-INT8 vs matrix-INT4 decoder on the exact same latent z!
                    w = obs_state.vae.dec_w.weight.detach().numpy()
                    b = obs_state.vae.dec_w.bias.detach().numpy()
                    v = obs_state.vae.dec_v.weight.detach().numpy()
                    c = obs_state.vae.dec_v.bias.detach().numpy()
                    z_np = np.asarray(z_vals, dtype=np.float32)
                    sw8 = np.maximum(np.max(np.abs(w), axis=1), 1e-8) / 127.0
                    sv8 = np.maximum(np.max(np.abs(v), axis=1), 1e-8) / 127.0
                    w_r8 = np.clip(np.rint(w / sw8[:, None]), -127, 127) * sw8[:, None]
                    v_r8 = np.clip(np.rint(v / sv8[:, None]), -127, 127) * sv8[:, None]
                    vae_r8 = 1.0 / (1.0 + np.exp(-(np.tanh(z_np @ w_r8.T + b) @ v_r8.T + c)))

                    sw4 = max(float(np.max(np.abs(w))), 1e-8) / 7.0
                    sv4 = max(float(np.max(np.abs(v))), 1e-8) / 7.0
                    w_m4 = np.clip(np.rint(w / sw4), -8, 7) * sw4
                    v_m4 = np.clip(np.rint(v / sv4), -8, 7) * sv4
                    vae_m4 = 1.0 / (1.0 + np.exp(-(np.tanh(z_np @ w_m4.T + b) @ v_m4.T + c)))

                    species = int(np.clip(int(body.get("species", 0)), 0, 5))
                    palette = int(np.clip(int(body.get("palette", 0)), 0, 3))
                    wings_scale = float(np.clip(float(body.get("wings_scale", 1.0)), 0.0, 2.0))
                    yy, xx = np.mgrid[0:16, 0:16]
                    mask = np.zeros((1, 5, 16, 16), dtype=np.float32)
                    mask[0, 0] = (((xx - 8) ** 2 + (yy - 9) ** 2) > 22).astype(np.float32)
                    mask[0, 1] = (((xx - 8) ** 2 + (yy - 9) ** 2) <= 22).astype(np.float32)
                    mask[0, 2] = (((xx - 8) ** 2 + (yy - 4) ** 2) <= 7).astype(np.float32)
                    mask[0, 3] = (((np.abs(xx - 8) >= 4) & (np.abs(yy - 9) <= (1 + int(wings_scale > 0.7)))) * min(1.0, wings_scale)).astype(np.float32)
                    mask[0, 4] = ((yy == 4) & ((xx == 6) | (xx == 10))).astype(np.float32)
                    with torch.no_grad():
                        rgb = obs_state.spade(
                            torch.from_numpy(mask),
                            torch.tensor([species], dtype=torch.long),
                            torch.tensor([palette], dtype=torch.long),
                        )[0].permute(1, 2, 0).numpy()

                    mesh_info = None
                    if body.get("export_3d"):
                        mesh_info = export_neural_heightfield_obj_and_gltf(
                            vae_fp32.reshape(16, 20),
                            root / "exports/workbench/observatory_surface.obj",
                            root / "exports/workbench/observatory_surface.gltf",
                        )

                    self._send_json({
                        "z": z_vals,
                        "sign_width": 20,
                        "sign_height": 16,
                        "vae_fp32_pixels": [round(float(x), 4) for x in vae_fp32],
                        "vae_row_int8_pixels": [round(float(x), 4) for x in vae_r8],
                        "vae_matrix_int4_pixels": [round(float(x), 4) for x in vae_m4],
                        "row_int8_rmse": round(float(np.sqrt(np.mean((vae_fp32 - vae_r8) ** 2))), 5),
                        "matrix_int4_rmse": round(float(np.sqrt(np.mean((vae_fp32 - vae_m4) ** 2))), 5),
                        "spade_rgb_16x16x3": np.round(rgb, 4).tolist(),
                        "mesh_export": mesh_info,
                    })
                return

            if route == "/api/language":
                with obs_state.lock:
                    obs_state.ensure_rhizome_loaded()
                    assert obs_state.rhizome_model is not None
                    vocab = obs_state.rhizome_vocab
                    tok2id = {w: i for i, w in enumerate(vocab)}

                    e1 = str(body.get("entity1", "xylophone42"))
                    v1 = str(body.get("value1", "aurum51"))
                    e2 = str(body.get("entity2", "quasar88"))
                    v2 = str(body.get("value2", "solaris05"))
                    query_e = str(body.get("query_entity", e1))
                    words = ["<bos>", "entity", e1, "holds", "code", v1, "entity", e2, "holds", "code", v2, "query", query_e, "->"]
                    ids = [tok2id.get(w, tok2id["alpha"]) for w in words]
                    x_t = torch.tensor([ids], dtype=torch.long)
                    cands = [tok2id.get(w, 1) for w in (v1, v2, "crimson", "vault3")]
                    with torch.no_grad():
                        dist, aux = obs_state.rhizome_model.forward_probs(x_t)
                        probs = dist[0, -1].numpy()
                        gate = float(aux["gate"][0, -1].item())
                        fc_id = cands[int(np.argmax(probs[cands]))]
                        fg_id = int(obs_state.rhizome_model.greedy_generate(x_t, max_new_tokens=1)[0, 0])

                    top_idx = np.argsort(-probs)[:5]
                    # Also execute live AXIOM exact unit chain vs compiled neural register graph
                    init_val = int(body.get("axiom_initial", 14))
                    ratios = [int(r) for r in body.get("axiom_ratios", [3, 5, 2])[:6]]
                    budget = int(body.get("axiom_budget", 450))
                    t_sw0 = time.perf_counter()
                    for _ in range(50):
                        sw_val, sw_ok = exact_unit_chain_interpreter(init_val, ratios, budget)
                    sw_us = ((time.perf_counter() - t_sw0) * 1e6) / 50.0

                    t_ng0 = time.perf_counter()
                    ng_val, ng_ok = obs_state.axiom_graph.execute_chain(init_val, ratios, budget)
                    ng_us = (time.perf_counter() - t_ng0) * 1e6

                    knap_best = exact_constraint_table_solver([(12, 25), (18, 40), (22, 50), (9, 19)], cap=40)

                    self._send_json({
                        "context_tokens": words,
                        "pointer_copy_gate_g": round(gate, 4),
                        "forced_choice_prediction": vocab[fc_id],
                        "free_generation_prediction": vocab[fg_id],
                        "top_5_distribution": [
                            {"token": vocab[int(i)], "prob": round(float(probs[int(i)]), 4)}
                            for i in top_idx
                        ],
                        "axiom_exact_reasoning": {
                            "initial_value": init_val,
                            "ratios": ratios,
                            "budget": budget,
                            "software_interpreter_value": sw_val,
                            "software_within_budget": sw_ok,
                            "software_latency_us": round(sw_us, 3),
                            "compiled_neural_graph_value": ng_val,
                            "compiled_neural_within_budget": ng_ok,
                            "compiled_neural_latency_us": round(ng_us, 2),
                            "software_speedup_x": round(ng_us / max(0.01, sw_us), 1),
                            "knapsack_table_optimum_cap40": knap_best,
                        },
                    })
                return

            self._send_json({"error": f"Unknown POST route {route}"}, status=404)

    return ObservatoryHandler


def run_observatory_server(
    workspace: str | Path = ".",
    host: str = "127.0.0.1",
    port: int = 8765,
    self_test: bool = False,
) -> dict[str, Any]:
    """Start the local AION Intelligence Observatory server (or execute a deterministic full-API HTTP self-test)."""
    state = ObservatoryState(workspace)
    handler_cls = make_handler(state)
    bind_port = 0 if self_test else int(port)
    httpd = ThreadingHTTPServer((host, bind_port), handler_cls)
    actual_port = httpd.server_address[1]
    base_url = f"http://{host}:{actual_port}"

    if self_test:
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            def _get(p: str) -> Any:
                with urllib.request.urlopen(base_url + p, timeout=15) as r:
                    return r.status, r.read()

            def _post(p: str, obj: dict[str, Any]) -> Any:
                req = urllib.request.Request(
                    base_url + p,
                    data=json.dumps(obj).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=25) as r:
                    return r.status, json.loads(r.read().decode("utf-8"))

            s_idx, html_bytes = _get("/")
            s_stat, stat_bytes = _get("/api/status")
            s_ev, ev_bytes = _get("/api/evidence")
            s_con, con_bytes = _get("/api/connectome?stim_pop=0&lesion=0.2")
            s_rst, rst_obj = _post("/api/env/reset", {"seed": 40005, "regime": "mixed_corruption"})
            s_stp, stp_obj = _post("/api/env/step", {})
            assert state.agent is not None and state.env is not None
            agent_before = state.agent
            trace_before = copy.deepcopy(agent_before.intervention_trace)
            macs_before = agent_before.extra_macs_spent
            sim_step_before = state.env.t
            s_cf, cf_obj = _post("/api/counterfactual", {"arms": [0, 1, 2, 10], "horizon": 4})
            branch_isolation = (
                state.agent is agent_before
                and state.agent.step_idx == len(trace_before)
                and state.agent.extra_macs_spent == macs_before
                and len(state.agent.intervention_trace) == len(trace_before)
                and state.env.t == sim_step_before
            )
            s_cmp, cmp_obj = _post("/api/compress", {"bits": 4, "scale_mode": "row"})
            s_gen, gen_obj = _post("/api/generate", {"z": [0.5, -0.5, 1.0, 0.0], "species": 2, "palette": 1, "export_3d": True})
            s_lng, lng_obj = _post("/api/language", {"entity1": "xylophone42", "value1": "aurum51", "query_entity": "xylophone42"})

            return {
                "self_test_passed": branch_isolation and all(code == 200 for code in (s_idx, s_stat, s_ev, s_con, s_rst, s_stp, s_cf, s_cmp, s_gen, s_lng)),
                "html_bytes": len(html_bytes),
                "status_online": json.loads(stat_bytes.decode("utf-8"))["status"],
                "evidence_receipt_count": len(json.loads(ev_bytes.decode("utf-8"))["receipts"]),
                "connectome_populations": len(json.loads(con_bytes.decode("utf-8"))["populations"]),
                "step_chosen_arms": stp_obj["chosen_arm_names"],
                "counterfactual_branches": len(cf_obj["branches"]),
                "counterfactual_branch_isolation": branch_isolation,
                "compressed_probe_bytes": cmp_obj["serialized_package_bytes"],
                "vae_row_int8_rmse": gen_obj["row_int8_rmse"],
                "vae_matrix_int4_rmse": gen_obj["matrix_int4_rmse"],
                "rhizome_copy_gate": lng_obj["pointer_copy_gate_g"],
                "rhizome_free_gen": lng_obj["free_generation_prediction"],
                "axiom_software_speedup_x": lng_obj["axiom_exact_reasoning"]["software_speedup_x"],
            }
        finally:
            httpd.shutdown()
            httpd.server_close()

    print(f"AION Intelligence Observatory serving at {base_url} (Ctrl+C to stop)", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return {"served_url": base_url}
