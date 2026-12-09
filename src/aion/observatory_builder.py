"""Self-Contained HTML5/CSS/JS Builder for AION Intelligence Observatory & Focused Studios (Section 22).

Embeds real trained row-scaled INT8 CompactSignVAE weights, real 28-population Drosophila LIF circuit
connectivity, real ordered 3-ray metric-tree & exact AXIOM solvers, and real measured JSON receipts from
`evidence/` for 100% functional `file://` offline operation, while seamlessly upgrading to live `/api/*`
PyTorch + C99 + WebAssembly execution when served via `python -m aion serve`.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any
import numpy as np
import torch
import torch.nn.functional as F

from aion.biogenesis.connectome import build_drosophila_28pop_motif
from aion.core.metacontroller import INTERVENTION_CATALOG
from aion.nanoforge.generators import CompactSignVAE, generate_synthetic_sign_dataset
from aion.nexus.evidence import sanitize_public_paths


def _get_or_train_vae_int8_bundle(root: Path) -> dict[str, Any]:
    vae = CompactSignVAE(4, 64, 320)
    ck = root / "checkpoints/nanoforge_sign_vae.pt"
    if ck.exists():
        vae.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
    else:
        torch.manual_seed(7301)
        data = torch.from_numpy(generate_synthetic_sign_dataset(384, seed=7301))
        opt = torch.optim.AdamW(vae.parameters(), lr=7e-3)
        for _ in range(45):
            vae.train()
            rec, mu, lv = vae(data)
            loss = F.binary_cross_entropy(rec, data) - 0.003 * torch.mean(1.0 + lv - mu.pow(2) - lv.exp())
            opt.zero_grad()
            loss.backward()
            opt.step()
        ck.parent.mkdir(parents=True, exist_ok=True)
        torch.save(vae.state_dict(), ck)

    vae.eval()
    w = vae.dec_w.weight.detach().cpu().numpy().astype(np.float32)
    b = vae.dec_w.bias.detach().cpu().numpy().astype(np.float32)
    v = vae.dec_v.weight.detach().cpu().numpy().astype(np.float32)
    c = vae.dec_v.bias.detach().cpu().numpy().astype(np.float32)

    sw = (np.maximum(np.max(np.abs(w), axis=1), 1e-8) / 127.0).astype(np.float32)
    qw = np.clip(np.rint(w / sw[:, None]), -127, 127).astype(np.int8)
    sv = (np.maximum(np.max(np.abs(v), axis=1), 1e-8) / 127.0).astype(np.float32)
    qv = np.clip(np.rint(v / sv[:, None]), -127, 127).astype(np.int8)

    # Matrix-wise INT4 comparison weights so the user can inspect real matrix-INT4 vs row-INT8 distortion offline!
    sw4 = float(max(float(np.max(np.abs(w))), 1e-8) / 7.0)
    qw4 = np.clip(np.rint(w / sw4), -8, 7).astype(np.int8)
    sv4 = float(max(float(np.max(np.abs(v))), 1e-8) / 7.0)
    qv4 = np.clip(np.rint(v / sv4), -8, 7).astype(np.int8)

    return {
        "width": 20,
        "height": 16,
        "hidden": 64,
        "latent": 4,
        "qw_b64": base64.b64encode(qw.tobytes()).decode("ascii"),
        "sw_b64": base64.b64encode(sw.tobytes()).decode("ascii"),
        "b_b64": base64.b64encode(b.tobytes()).decode("ascii"),
        "qv_b64": base64.b64encode(qv.tobytes()).decode("ascii"),
        "sv_b64": base64.b64encode(sv.tobytes()).decode("ascii"),
        "c_b64": base64.b64encode(c.tobytes()).decode("ascii"),
        "qw4_b64": base64.b64encode(qw4.tobytes()).decode("ascii"),
        "sw4": round(sw4, 7),
        "qv4_b64": base64.b64encode(qv4.tobytes()).decode("ascii"),
        "sv4": round(sv4, 7),
    }


def _collect_compact_snapshot(root: Path) -> dict[str, Any]:
    ev_dir = root / "evidence"
    receipts: dict[str, Any] = {}
    if ev_dir.exists():
        for p in sorted(ev_dir.glob("*.json")):
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
                # Strip verbose per-seed episode vectors if any to keep HTML brisk (<250 KB)
                if isinstance(obj, dict) and "seed_runs" in obj:
                    obj = {k: v for k, v in obj.items() if k != "seed_runs"}
                receipts[p.stem] = obj
            except Exception:
                continue

    pops, adj = build_drosophila_28pop_motif()
    edges = [
        {"src": int(s), "dst": int(d), "w": round(float(adj[d, s]), 4)}
        for d in range(adj.shape[0])
        for s in range(adj.shape[1])
        if abs(float(adj[d, s])) > 1e-6
    ]
    prereg = {}
    if (root / "research/preregistration.json").exists():
        prereg = json.loads((root / "research/preregistration.json").read_text(encoding="utf-8"))
    dep_count = 0
    if (root / "research/dependency_graph.json").exists():
        dg = json.loads((root / "research/dependency_graph.json").read_text(encoding="utf-8"))
        dep_count = len(dg.get("dependencies", []))

    return sanitize_public_paths({
        "dependency_count": dep_count,
        "preregistration": prereg,
        "receipts": receipts,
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
        "connectome_28pop": {
            "disclaimer": "Reduced 28-population educational Drosophila LIF circuit motif (not full 139,255-neuron FlyWire).",
            "populations": pops,
            "edges": edges,
        },
        "vae_int8": _get_or_train_vae_int8_bundle(root),
    })


SHARED_CSS = r"""
@property --fade-start {
  syntax: "<length>";
  inherits: false;
  initial-value: 0px;
}
@property --fade-end {
  syntax: "<length>";
  inherits: false;
  initial-value: 0px;
}

:root {
  --bg-light: #f5f7fb;
  --bg-dark: #0c111b;
  --surface-light: #ffffff;
  --surface-dark: #141c2b;
  --surface-alt-light: #edf1f8;
  --surface-alt-dark: #1b2538;
  --text-light: #111827;
  --text-dark: #e6edf7;
  --muted-light: #4b5563;
  --muted-dark: #97a6ba;
  --border-light: #d0d8e6;
  --border-dark: #2a3954;
  --accent-light: #0057b8;
  --accent-dark: #4cc2ff;
  --ok-light: #0e7a46;
  --ok-dark: #3dd68c;
  --warn-light: #9a5b00;
  --warn-dark: #f5b942;
  --bad-light: #b42318;
  --bad-dark: #ff6b6b;
  --scroll-track-light: #e6ebf4;
  --scroll-track-dark: #121927;
  --scroll-thumb-light: #69778c;
  --scroll-thumb-dark: #7d8fa8;

  --bg: var(--bg-light);
  --surface: var(--surface-light);
  --surface-alt: var(--surface-alt-light);
  --text: var(--text-light);
  --muted: var(--muted-light);
  --border: var(--border-light);
  --accent: var(--accent-light);
  --ok: var(--ok-light);
  --warn: var(--warn-light);
  --bad: var(--bad-light);
  --scroll-track: var(--scroll-track-light);
  --scroll-thumb: var(--scroll-thumb-light);

  color-scheme: light dark;
  accent-color: var(--accent);
  scrollbar-color: var(--scroll-thumb) var(--scroll-track);
}

@media (prefers-color-scheme: dark) {
  :root {
    --bg: var(--bg-dark);
    --surface: var(--surface-dark);
    --surface-alt: var(--surface-alt-dark);
    --text: var(--text-dark);
    --muted: var(--muted-dark);
    --border: var(--border-dark);
    --accent: var(--accent-dark);
    --ok: var(--ok-dark);
    --warn: var(--warn-dark);
    --bad: var(--bad-dark);
    --scroll-track: var(--scroll-track-dark);
    --scroll-thumb: var(--scroll-thumb-dark);
  }
}

@supports (color: light-dark(white, black)) {
  :root {
    --bg: light-dark(var(--bg-light), var(--bg-dark));
    --surface: light-dark(var(--surface-light), var(--surface-dark));
    --surface-alt: light-dark(var(--surface-alt-light), var(--surface-alt-dark));
    --text: light-dark(var(--text-light), var(--text-dark));
    --muted: light-dark(var(--muted-light), var(--muted-dark));
    --border: light-dark(var(--border-light), var(--border-dark));
    --accent: light-dark(var(--accent-light), var(--accent-dark));
    --ok: light-dark(var(--ok-light), var(--ok-dark));
    --warn: light-dark(var(--warn-light), var(--warn-dark));
    --bad: light-dark(var(--bad-light), var(--bad-dark));
    --scroll-track: light-dark(var(--scroll-track-light), var(--scroll-track-dark));
    --scroll-thumb: light-dark(var(--scroll-thumb-light), var(--scroll-thumb-dark));
  }
}

*, *::before, *::after { box-sizing: border-box; }
body {
  margin: 0;
  font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  background: var(--bg);
  color: var(--text);
  line-height: 1.48;
}
header.topbar {
  background: var(--surface);
  border-block-end: 1px solid var(--border);
  padding: 0.9rem 1.4rem;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
}
.brand-title { font-size: 1.15rem; font-weight: 700; letter-spacing: 0.01em; margin: 0; }
.brand-sub { font-size: 0.82rem; color: var(--muted); margin: 0.1rem 0 0; }
.badge {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  padding: 0.25rem 0.65rem;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 600;
  border: 1px solid var(--border);
  background: var(--surface-alt);
}
.badge.online { color: var(--ok); border-color: var(--ok); }
.badge.offline { color: var(--warn); border-color: var(--warn); }

main.shell {
  max-inline-size: 1440px;
  margin-inline: auto;
  padding: 1rem 1.25rem 2.5rem;
}

/* Single-row accessible scrolling tablist with scroll-driven edge masks */
.tablist.scroller {
  display: flex;
  overflow-x: auto;
  border-block-end: 1px solid var(--border);
  background: var(--surface);
  border-radius: 0.6rem 0.6rem 0 0;
  scroll-snap-type: inline proximity;
  --fade-size: 2.5rem;
  scroll-padding-inline: var(--fade-size);
  --fade-dir: right;
  --fade-start-pos: 0;
  --fade-end-pos: 100%;
  mask:
    linear-gradient(black, black) no-clip subtract,
    linear-gradient(to var(--fade-dir), black, transparent) var(--fade-start-pos) 0 / var(--fade-start) 100% no-repeat no-clip,
    linear-gradient(to var(--fade-dir), transparent, black) var(--fade-end-pos) 0 / var(--fade-end) 100% no-repeat no-clip;
  animation: reveal-fade-start linear both, hide-fade-end linear both;
  animation-timeline: scroll(self inline);
  animation-range: 0 var(--fade-size), calc(100% - var(--fade-size)) 100%;
}
@keyframes reveal-fade-start { to { --fade-start: var(--fade-size); } }
@keyframes hide-fade-end { from { --fade-end: var(--fade-size); } }
.tablist.scroller.more-start { --fade-start: var(--fade-size); }
.tablist.scroller.more-end { --fade-end: var(--fade-size); }

[role="tab"] {
  position: relative;
  flex: none;
  scroll-snap-align: start;
  appearance: none;
  background: transparent;
  border: 0;
  color: var(--muted);
  font: inherit;
  font-size: 0.9rem;
  font-weight: 600;
  padding: 0.8rem 1.05rem;
  cursor: pointer;
  white-space: nowrap;
}
[role="tab"]:hover { color: var(--text); }
[role="tab"]:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }
[role="tab"][aria-selected="true"] {
  color: var(--accent);
}
[role="tab"][aria-selected="true"]::after {
  content: "";
  position: absolute;
  inset: auto 0 0;
  border-block-end: 3px solid var(--accent);
}

/* Panels container: zero gap and zero padding/border on [role="tabpanel"] itself (hidden="until-found" rule) */
.panels-stack { display: block; }
[role="tabpanel"] { margin: 0; padding: 0; border: 0; background: none; }
.panel-inner {
  background: var(--surface);
  border: 1px solid var(--border);
  border-block-start: 0;
  border-radius: 0 0 0.6rem 0.6rem;
  padding: 1.25rem;
}

.grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(330px, 1fr)); gap: 1rem; }
.grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 1rem; }
.card {
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 0.55rem;
  padding: 1rem;
}
.card h3 { margin: 0 0 0.55rem; font-size: 0.98rem; }
.stat-row { display: flex; flex-wrap: wrap; gap: 0.75rem; margin-block-end: 0.9rem; }
.kpi {
  flex: 1 1 155px;
  background: var(--surface-alt);
  border: 1px solid var(--border);
  border-radius: 0.5rem;
  padding: 0.65rem 0.85rem;
}
.kpi .label { font-size: 0.76rem; color: var(--muted); display: block; }
.kpi .val { font-size: 1.18rem; font-weight: 700; font-variant-numeric: tabular-nums; }

button.btn {
  background: var(--accent);
  color: #ffffff;
  border: 1px solid transparent;
  border-radius: 0.42rem;
  padding: 0.45rem 0.85rem;
  font: inherit;
  font-size: 0.86rem;
  font-weight: 600;
  cursor: pointer;
}
@media (prefers-color-scheme: dark) {
  button.btn { color: #06121e; }
}
button.btn.secondary {
  background: var(--surface);
  color: var(--text);
  border-color: var(--border);
}
button.btn:disabled { opacity: 0.5; cursor: not-allowed; }

label.ctrl {
  display: flex;
  flex-direction: column;
  gap: 0.25rem;
  font-size: 0.82rem;
  margin-block-end: 0.6rem;
}
input[type="number"], input[type="text"], select {
  background: var(--surface);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 0.35rem;
  padding: 0.35rem 0.5rem;
  font: inherit;
}
pre.mono, code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.8rem;
}
pre.mono {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 0.45rem;
  padding: 0.75rem;
  overflow-x: auto;
  margin: 0.5rem 0 0;
}
canvas.viz {
  background: #0a0f18;
  border: 1px solid var(--border);
  border-radius: 0.45rem;
  image-rendering: pixelated;
  max-inline-size: 100%;
}

/* Container-query responsive sticky data tables */
.table-wrapper {
  overflow: auto;
  max-inline-size: 100%;
  max-block-size: min(500px, 78vh);
  container-type: inline-size;
  border: 1px solid var(--border);
  border-radius: 0.5rem;
  background: var(--surface);
}
table.data-table {
  inline-size: 100%;
  border-collapse: separate;
  border-spacing: 0;
  font-size: 0.83rem;
  font-variant-numeric: tabular-nums;
}
table.data-table caption {
  text-align: start;
  font-weight: 700;
  padding: 0.6rem 0.8rem;
  background: var(--surface-alt);
  border-block-end: 1px solid var(--border);
}
table.data-table thead {
  position: sticky;
  inset-block-start: 0;
  z-index: 2;
}
table.data-table thead th {
  background: var(--surface-alt);
  color: var(--text);
  text-align: start;
  padding: 0.55rem 0.75rem;
  border-block-end: 1px solid var(--border);
  white-space: nowrap;
}
table.data-table tbody th {
  position: sticky;
  inset-inline-start: 0;
  z-index: 1;
  background: var(--surface);
  text-align: start;
  padding: 0.5rem 0.75rem;
  border-block-end: 1px solid var(--border);
  font-weight: 600;
  white-space: nowrap;
}
table.data-table tbody td {
  padding: 0.5rem 0.75rem;
  border-block-end: 1px solid var(--border);
  white-space: nowrap;
}

@container (width < 600px) {
  table.data-table, table.data-table thead, table.data-table tbody,
  table.data-table tr, table.data-table th, table.data-table td {
    display: block;
  }
  table.data-table thead {
    display: none;
  }
  table.data-table tr {
    margin-block-end: 0.85rem;
    border: 1px solid var(--border);
  }
  table.data-table tbody th {
    position: sticky;
    inset-block-start: 0;
    z-index: 2;
    background: var(--surface-alt);
  }
  table.data-table td:nth-child(2)::before { content: var(--label-2, "Col 2") ": "; font-weight: 600; }
  table.data-table td:nth-child(3)::before { content: var(--label-3, "Col 3") ": "; font-weight: 600; }
  table.data-table td:nth-child(4)::before { content: var(--label-4, "Col 4") ": "; font-weight: 600; }
  table.data-table td:nth-child(5)::before { content: var(--label-5, "Col 5") ": "; font-weight: 600; }
  table.data-table td:nth-child(6)::before { content: var(--label-6, "Col 6") ": "; font-weight: 600; }
  table.data-table td:nth-child(7)::before { content: var(--label-7, "Col 7") ": "; font-weight: 600; }
}
"""


def _build_main_observatory_html(snapshot_json: str) -> str:
    return rf"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <title>AION Intelligence Observatory — SONAPSE-SUPERMIX-AION</title>
  <style>{SHARED_CSS}</style>
</head>
<body>
  <header class="topbar">
    <div>
      <h1 class="brand-title">SONAPSE-SUPERMIX-AION — Intelligence Observatory</h1>
      <p class="brand-sub">Adaptive Intelligence through Online Neural Reorganisation &bull; PI: Kai William Piper (GentleSnipe / kai9987kai)</p>
    </div>
    <div style="display:flex;gap:0.6rem;align-items:center;flex-wrap:wrap;">
      <span id="backend-badge" class="badge offline">Checking Runtime&hellip;</span>
      <a href="../embodied_lab/index.html" class="badge" style="text-decoration:none;color:inherit;">Embodied Lab</a>
      <a href="../generative_studio/index.html" class="badge" style="text-decoration:none;color:inherit;">Generative Studio</a>
      <a href="../language_lab/index.html" class="badge" style="text-decoration:none;color:inherit;">Language &amp; AXIOM Lab</a>
    </div>
  </header>

  <main class="shell">
    <div class="tabs">
      <div class="tablist scroller" focusgroup="tablist nomemory" role="tablist" aria-label="AION Intelligence Observatory Workbenches">
        <button type="button" role="tab" id="tab-arch" aria-selected="true" focusgroupstart>1. Architecture &amp; Connectome</button>
        <button type="button" role="tab" id="tab-embodied" aria-selected="false">2. Embodied Simulation</button>
        <button type="button" role="tab" id="tab-cf" aria-selected="false">3. Counterfactual Microscope</button>
        <button type="button" role="tab" id="tab-train" aria-selected="false">4. Training Workbench</button>
        <button type="button" role="tab" id="tab-compress" aria-selected="false">5. Compression Laboratory</button>
        <button type="button" role="tab" id="tab-gen" aria-selected="false">6. Generative Studio</button>
        <button type="button" role="tab" id="tab-lang" aria-selected="false">7. Language &amp; AXIOM Studio</button>
        <button type="button" role="tab" id="tab-evidence" aria-selected="false">8. Scientific Evidence &amp; Negatives</button>
      </div>

      <div class="panels-stack">
        <!-- PANEL 1: ARCHITECTURE & CONNECTOME EXPLORER -->
        <div role="tabpanel" id="panel-arch" aria-labelledby="tab-arch">
          <div class="panel-inner">
            <div class="stat-row" id="arch-kpis"></div>
            <div class="grid-2">
              <div class="card">
                <h3>28-Population Drosophila LIF Circuit Motif &amp; Virtual Optogenetics</h3>
                <p style="font-size:0.8rem;color:var(--muted);margin-top:0;">Reduced educational circuit motif (not full 139,255-neuron FlyWire). Runs real LIF differential integration with excitatory/inhibitory synapses and Maslov&ndash;Sneppen degree-preserving null comparison.</p>
                <canvas id="connectome-canvas" class="viz" width="520" height="300"></canvas>
                <div style="display:flex;gap:0.6rem;flex-wrap:wrap;margin-top:0.65rem;align-items:flex-end;">
                  <label class="ctrl" style="margin:0;flex:1 1 150px;">Optogenetic Target
                    <select id="opt-pop"></select>
                  </label>
                  <label class="ctrl" style="margin:0;flex:1 1 120px;">Acute Lesion Fraction
                    <input type="range" id="opt-lesion" min="0" max="0.8" step="0.1" value="0">
                  </label>
                  <button type="button" class="btn" id="btn-run-connectome">Simulate 70 LIF Steps</button>
                </div>
                <pre class="mono" id="connectome-out">Ready.</pre>
              </div>
              <div class="card">
                <h3>AION-CORE 16 Counterfactual Interventions &amp; AXON Bus</h3>
                <div tabindex="0" role="region" aria-labelledby="cap-interventions" class="table-wrapper">
                  <table class="data-table" style="--label-2:'Extra MACs';--label-3:'Extra RAM (B)';--label-4:'Mechanism';">
                    <caption id="cap-interventions">Registered AION-CORE Computational Interventions (Overhead Explicitly Counted)</caption>
                    <thead>
                      <tr><th scope="col">ID &amp; Name</th><th scope="col">Extra MACs</th><th scope="col">Extra RAM (B)</th><th scope="col">Mechanism</th></tr>
                    </thead>
                    <tbody id="interventions-tbody"></tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        </div>

        <!-- PANEL 2: EMBODIED SIMULATION -->
        <div role="tabpanel" id="panel-embodied" aria-labelledby="tab-embodied" hidden="until-found">
          <div class="panel-inner">
            <div class="grid-2">
              <div class="card">
                <h3>Partially Observable Multimodal Grid &amp; AION-SENTINEL v3</h3>
                <div style="display:flex;gap:0.75rem;flex-wrap:wrap;align-items:center;">
                  <canvas id="env-canvas" class="viz" width="288" height="288"></canvas>
                  <div style="flex:1 1 200px;">
                    <label class="ctrl">Regime
                      <select id="env-regime">
                        <option value="mixed_corruption">mixed_corruption (flips+dropout+lag+conflict)</option>
                        <option value="clean">clean</option>
                        <option value="ood_four_rooms">ood_four_rooms (unseen topology)</option>
                        <option value="modality_conflict">modality_conflict</option>
                      </select>
                    </label>
                    <label class="ctrl">World Seed <input type="number" id="env-seed" value="40005"></label>
                    <label class="ctrl">Bit-Flip Noise: <span id="lbl-noise">0.07</span>
                      <input type="range" id="env-noise" min="0" max="0.30" step="0.01" value="0.07">
                    </label>
                    <label class="ctrl">Frame Dropout: <span id="lbl-drop">0.22</span>
                      <input type="range" id="env-drop" min="0" max="0.60" step="0.02" value="0.22">
                    </label>
                    <label class="ctrl">Sensory Lag (steps): <span id="lbl-lag">1</span>
                      <input type="range" id="env-lag" min="0" max="2" step="1" value="1">
                    </label>
                    <div style="display:flex;gap:0.45rem;flex-wrap:wrap;margin-top:0.4rem;">
                      <button type="button" class="btn" id="btn-env-reset">Reset Episode</button>
                      <button type="button" class="btn secondary" id="btn-env-step">Step Neural Agent</button>
                      <button type="button" class="btn secondary" id="btn-env-auto">Run 10 Steps</button>
                    </div>
                  </div>
                </div>
                <pre class="mono" id="env-telemetry">Start `python -m aion serve` for live PyTorch AionCoreAgent stepping, or inspect measured E01/E02 trajectories in Tab 8.</pre>
              </div>
              <div class="card">
                <h3>Live State-Dependent Utility V(i, s) &amp; Sentinel 7-Hypothesis Posterior</h3>
                <pre class="mono" id="sentinel-bars">Sentinel posterior appears here on live step.</pre>
                <div tabindex="0" role="region" aria-labelledby="cap-live-v" class="table-wrapper" style="margin-top:0.65rem;">
                  <table class="data-table" style="--label-2:'E[dU]';--label-3:'Net V(i,s)';--label-4:'Uncert std';--label-5:'MACs';">
                    <caption id="cap-live-v">Predicted Counterfactual Intervention Utility V(i, s)</caption>
                    <thead>
                      <tr><th scope="col">Intervention</th><th scope="col">E[&Delta;U]</th><th scope="col">Net V(i,s)</th><th scope="col">Std</th><th scope="col">MACs</th></tr>
                    </thead>
                    <tbody id="live-v-tbody"></tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        </div>

        <!-- PANEL 3: COUNTERFACTUAL MICROSCOPE -->
        <div role="tabpanel" id="panel-cf" aria-labelledby="tab-cf" hidden="until-found">
          <div class="panel-inner">
            <div class="card">
              <h3>State-Cloned Counterfactual Microscope (Zero Mutation of Active Episode)</h3>
              <p style="font-size:0.84rem;color:var(--muted);margin-top:0;">Clones the exact RNG, environment state, Sentinel posterior, and GRU hidden state at the current timestep and executes parallel 6-step branches across candidate computational interventions.</p>
              <div style="display:flex;gap:0.6rem;flex-wrap:wrap;align-items:center;margin-bottom:0.8rem;">
                <label class="ctrl" style="margin:0;flex-direction:row;align-items:center;gap:0.4rem;">Rollout Horizon
                  <input type="number" id="cf-horizon" value="6" min="1" max="12" style="inline-size:4.5rem;">
                </label>
                <button type="button" class="btn" id="btn-run-cf">Clone Current State &amp; Compare Interventions</button>
              </div>
              <div tabindex="0" role="region" aria-labelledby="cap-cf-table" class="table-wrapper">
                <table class="data-table" style="--label-2:'Return';--label-3:'dU vs Arm 0';--label-4:'Extra MACs';--label-5:'Extra RAM (B)';--label-6:'Hazards';--label-7:'Actions';">
                  <caption id="cap-cf-table">Paired Counterfactual Branch Outcomes from Identical Cloned State</caption>
                  <thead>
                    <tr><th scope="col">Branch Arm</th><th scope="col">Return</th><th scope="col">&Delta;U vs Arm 0</th><th scope="col">Extra MACs</th><th scope="col">Extra RAM (B)</th><th scope="col">Hazards</th><th scope="col">Action Trace</th></tr>
                  </thead>
                  <tbody id="cf-tbody"></tbody>
                </table>
              </div>
            </div>
          </div>
        </div>

        <!-- PANEL 4: TRAINING WORKBENCH -->
        <div role="tabpanel" id="panel-train" aria-labelledby="tab-train" hidden="until-found">
          <div class="panel-inner">
            <div class="grid-2">
              <div class="card">
                <h3>Genuine CPU Training Workbench (No Pre-Baked Loss Curves)</h3>
                <p style="font-size:0.83rem;color:var(--muted);margin-top:0;">Executes real PyTorch gradient/counterfactual training via <code>POST /api/train</code> and writes SHA-256 verified checkpoints to <code>checkpoints/</code>.</p>
                <label class="ctrl">Training Target
                  <select id="tr-task">
                    <option value="e01_metacontrol">AION-CORE Trunk + Counterfactual InterventionValueNetwork</option>
                    <option value="sign_vae">AION-NANOFORGE CompactSignVAE (4&rarr;64&rarr;320)</option>
                  </select>
                </label>
                <div style="display:flex;gap:0.65rem;flex-wrap:wrap;">
                  <label class="ctrl" style="flex:1;">Epochs <input type="number" id="tr-epochs" value="5" min="1" max="20"></label>
                  <label class="ctrl" style="flex:1;">Episodes (E01) <input type="number" id="tr-eps" value="40" min="16" max="120"></label>
                  <label class="ctrl" style="flex:1;">Learning Rate <input type="number" id="tr-lr" value="0.006" step="0.001"></label>
                </div>
                <button type="button" class="btn" id="btn-run-train">Execute Real CPU Training Job</button>
              </div>
              <div class="card">
                <h3>Measured Training Telemetry &amp; Checkpoint Receipt</h3>
                <canvas id="train-canvas" class="viz" width="460" height="190"></canvas>
                <pre class="mono" id="train-out">Requires live `python -m aion serve` backend (offline mode never fabricates training runs).</pre>
              </div>
            </div>
          </div>
        </div>

        <!-- PANEL 5: COMPRESSION LABORATORY -->
        <div role="tabpanel" id="panel-compress" aria-labelledby="tab-compress" hidden="until-found">
          <div class="panel-inner">
            <div class="grid-2">
              <div class="card">
                <h3>AION-STREAM-X Quantisation &amp; 4-Category Memory Probe</h3>
                <div style="display:flex;gap:0.65rem;flex-wrap:wrap;align-items:flex-end;">
                  <label class="ctrl" style="flex:1;">Weight Precision
                    <select id="cmp-bits">
                      <option value="2">INT2 (2-bit packed)</option>
                      <option value="3">INT3 (3-bit packed)</option>
                      <option value="4" selected>INT4 (4-bit packed)</option>
                      <option value="8">INT8 (8-bit packed)</option>
                      <option value="16">FP16</option>
                    </select>
                  </label>
                  <label class="ctrl" style="flex:1;">Scaling Granularity
                    <select id="cmp-scale">
                      <option value="row" selected>Row-wise FP16 scale</option>
                      <option value="matrix">Matrix-wise global scale (NR-PROM-003 control)</option>
                    </select>
                  </label>
                  <button type="button" class="btn" id="btn-run-compress">Pack PIC2 &amp; Audit Parity</button>
                </div>
                <pre class="mono" id="compress-out">Select bit-width &amp; scaling granularity to serialize a real PIC2 container and compare against FP16/INT4 reference.</pre>
              </div>
              <div class="card">
                <h3>Graduated Deployment Model Family (SEED &rarr; ATLAS)</h3>
                <div tabindex="0" role="region" aria-labelledby="cap-family" class="table-wrapper">
                  <table class="data-table" style="--label-2:'Format';--label-3:'Package Bytes';--label-4:'Ceiling';--label-5:'S4 Heap (B)';--label-6:'Within Ceiling';">
                    <caption id="cap-family">Four-Category Storage &amp; Memory Accounting Across Exported Model Family</caption>
                    <thead>
                      <tr><th scope="col">Tier</th><th scope="col">Format</th><th scope="col">Package Bytes</th><th scope="col">Ceiling</th><th scope="col">S4 Weight Heap</th><th scope="col">Pass</th></tr>
                    </thead>
                    <tbody id="family-tbody"></tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        </div>

        <!-- PANEL 6: GENERATIVE STUDIO -->
        <div role="tabpanel" id="panel-gen" aria-labelledby="tab-gen" hidden="until-found">
          <div class="panel-inner">
            <div class="grid-2">
              <div class="card">
                <h3>CompactSignVAE (4&rarr;64&rarr;320) — Real Packed INT8 vs Matrix-INT4 Neural Decoder</h3>
                <p style="font-size:0.81rem;color:var(--muted);margin-top:0;">Runs genuine trained neural weights directly in JavaScript <code>Int8Array</code> even offline via <code>file://</code>, comparing row-scaled INT8 against matrix-scaled INT4 distortion.</p>
                <div style="display:flex;gap:1rem;flex-wrap:wrap;align-items:center;">
                  <div>
                    <div style="font-size:0.75rem;color:var(--muted);margin-bottom:0.2rem;">Row-Scaled INT8</div>
                    <canvas id="vae-r8-canvas" class="viz" width="180" height="144"></canvas>
                  </div>
                  <div>
                    <div style="font-size:0.75rem;color:var(--muted);margin-bottom:0.2rem;">Matrix-Scaled INT4</div>
                    <canvas id="vae-m4-canvas" class="viz" width="180" height="144"></canvas>
                  </div>
                </div>
                <div class="grid-2" style="margin-top:0.65rem;gap:0.5rem;">
                  <label class="ctrl" style="margin:0;">Latent z0: <span id="lz0">0.80</span><input type="range" id="z0" min="-4" max="4" step="0.1" value="0.8"></label>
                  <label class="ctrl" style="margin:0;">Latent z1: <span id="lz1">-0.60</span><input type="range" id="z1" min="-4" max="4" step="0.1" value="-0.6"></label>
                  <label class="ctrl" style="margin:0;">Latent z2: <span id="lz2">1.10</span><input type="range" id="z2" min="-4" max="4" step="0.1" value="1.1"></label>
                  <label class="ctrl" style="margin:0;">Latent z3: <span id="lz3">0.20</span><input type="range" id="z3" min="-4" max="4" step="0.1" value="0.2"></label>
                </div>
                <div style="display:flex;gap:0.5rem;flex-wrap:wrap;margin-top:0.65rem;">
                  <button type="button" class="btn secondary" id="btn-export-obj">Download Wavefront .OBJ Mesh</button>
                </div>
                <pre class="mono" id="vae-metrics">Decoding real trained INT8 weights...</pre>
              </div>
              <div class="card">
                <h3>Conditional SPADE / U-Net Anatomy Synthesiser (Live PyTorch Backend)</h3>
                <canvas id="spade-canvas" class="viz" width="176" height="176"></canvas>
                <div style="display:flex;gap:0.5rem;flex-wrap:wrap;margin-top:0.65rem;">
                  <label class="ctrl" style="flex:1;">Species ID (0..5)<input type="number" id="sp-species" value="2" min="0" max="5"></label>
                  <label class="ctrl" style="flex:1;">Skin Palette (0..3)<input type="number" id="sp-palette" value="1" min="0" max="3"></label>
                  <label class="ctrl" style="flex:1;">Limb/Wing Scale<input type="number" id="sp-wings" value="1.2" min="0" max="2" step="0.2"></label>
                </div>
                <button type="button" class="btn" id="btn-run-spade">Synthesise SPADE Sprite &amp; glTF 2.0</button>
                <pre class="mono" id="spade-out">Connect `python -m aion serve` to run live PyTorch SPADE U-Net synthesis.</pre>
              </div>
            </div>
          </div>
        </div>

        <!-- PANEL 7: LANGUAGE & AXIOM REASONING STUDIO -->
        <div role="tabpanel" id="panel-lang" aria-labelledby="tab-lang" hidden="until-found">
          <div class="panel-inner">
            <div class="grid-2">
              <div class="card">
                <h3>AION-RHIZOME Contextual Pointer Copying &amp; 3-Ray Metric-Tree Fold</h3>
                <p style="font-size:0.81rem;color:var(--muted);margin-top:0;">Separates 4-way forced-choice recognition from unrestricted vocabulary generation on novel context entities using <code>P(y) = (1 - g)P_vocab(y) + g P_copy(y)</code>.</p>
                <div style="display:flex;gap:0.5rem;flex-wrap:wrap;">
                  <label class="ctrl" style="flex:1;">Entity 1 <input type="text" id="rh-e1" value="xylophone42"></label>
                  <label class="ctrl" style="flex:1;">Code 1 <input type="text" id="rh-v1" value="aurum51"></label>
                </div>
                <div style="display:flex;gap:0.5rem;flex-wrap:wrap;">
                  <label class="ctrl" style="flex:1;">Entity 2 <input type="text" id="rh-e2" value="quasar88"></label>
                  <label class="ctrl" style="flex:1;">Code 2 <input type="text" id="rh-v2" value="solaris05"></label>
                </div>
                <label class="ctrl">Query Target Entity
                  <select id="rh-q"><option value="e1">Entity 1</option><option value="e2">Entity 2</option></select>
                </label>
                <button type="button" class="btn" id="btn-run-rhizome">Evaluate Pointer Copy &amp; Tripod Fold</button>
                <pre class="mono" id="rhizome-out">Ready.</pre>
              </div>
              <div class="card">
                <h3>AION-AXIOM Exact Deterministic vs Compiled Neural Graph</h3>
                <p style="font-size:0.81rem;color:var(--muted);margin-top:0;">Routes exact multi-hop conversion &amp; 0-1 knapsack constraint tasks to deterministic algorithms rather than forcing slower neural arithmetic.</p>
                <div style="display:flex;gap:0.5rem;flex-wrap:wrap;">
                  <label class="ctrl" style="flex:1;">Initial Value <input type="number" id="ax-init" value="14"></label>
                  <label class="ctrl" style="flex:1;">Ratios (comma) <input type="text" id="ax-ratios" value="3,5,2"></label>
                  <label class="ctrl" style="flex:1;">Budget Cap <input type="number" id="ax-budget" value="450"></label>
                </div>
                <button type="button" class="btn" id="btn-run-axiom">Run Exact AXIOM Solver</button>
                <pre class="mono" id="axiom-out">Ready.</pre>
              </div>
            </div>
          </div>
        </div>

        <!-- PANEL 8: SCIENTIFIC EVIDENCE & NEGATIVE RESULTS DASHBOARD -->
        <div role="tabpanel" id="panel-evidence" aria-labelledby="tab-evidence" hidden="until-found">
          <div class="panel-inner">
            <div class="grid-2">
              <div class="card">
                <h3>Principal Experiment E01 — Matched Baselines vs AION Metacontroller</h3>
                <div tabindex="0" role="region" aria-labelledby="cap-e01" class="table-wrapper">
                  <table class="data-table" style="--label-2:'Class';--label-3:'Mixed Corrupt';--label-4:'Clean';--label-5:'OOD 4-Rooms';--label-6:'MACs/Ep';">
                    <caption id="cap-e01">Measured E01 Counterfactual Resource Allocation Summary</caption>
                    <thead>
                      <tr><th scope="col">System</th><th scope="col">Evidence Class</th><th scope="col">Mixed Corrupt</th><th scope="col">Clean</th><th scope="col">OOD 4-Rooms</th><th scope="col">Mean MACs/Ep</th></tr>
                    </thead>
                    <tbody id="e01-tbody"></tbody>
                  </table>
                </div>
              </div>
              <div class="card">
                <h3>Verified Empirical Ledger &amp; Preserved Negative Results</h3>
                <div tabindex="0" role="region" aria-labelledby="cap-ledger" class="table-wrapper">
                  <table class="data-table" style="--label-2:'Campaign';--label-3:'Class';--label-4:'Summary';">
                    <caption id="cap-ledger">NEXUS Empirical Evidence</caption>
                    <thead>
                      <tr><th scope="col">Claim ID</th><th scope="col">Exp</th><th scope="col">Classification</th><th scope="col">Finding / Metric</th></tr>
                    </thead>
                    <tbody id="ledger-tbody"></tbody>
                  </table>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  </main>

  <script id="embedded-snapshot" type="application/json">{snapshot_json}</script>
  <script>
  (() => {{
    const SNAP = JSON.parse(document.getElementById('embedded-snapshot').textContent);
    let LIVE_ONLINE = false;
    let LIVE_RECEIPTS = SNAP.receipts || {{}};

    // --- Accessible Tablist (focusgroup + roving keyboard fallback + hidden="until-found" beforematch) ---
    const tablist = document.querySelector('[role="tablist"]');
    const tabs = Array.from(tablist.querySelectorAll('[role="tab"]'));
    const panels = tabs.map(t => document.querySelector(`[role="tabpanel"][aria-labelledby="${{t.id}}"]`));

    function selectTab(selected, moveFocus = false) {{
      tabs.forEach((tab, idx) => {{
        const active = tab === selected;
        tab.setAttribute('aria-selected', active ? 'true' : 'false');
        tab.toggleAttribute('focusgroupstart', active);
        if (!('focusGroup' in HTMLElement.prototype)) {{
          tab.tabIndex = active ? 0 : -1;
        }}
        const panel = panels[idx];
        if (active) {{
          panel.removeAttribute('hidden');
        }} else {{
          panel.setAttribute('hidden', 'until-found');
        }}
      }});
      selected.scrollIntoView({{ block: 'nearest', inline: 'nearest', container: 'nearest' }});
      if (moveFocus) selected.focus();
    }}

    tabs.forEach((tab, idx) => {{
      tab.addEventListener('click', () => selectTab(tab, false));
      panels[idx].addEventListener('beforematch', () => selectTab(tab, false));
    }});

    if (!('focusGroup' in HTMLElement.prototype)) {{
      tabs.forEach((t, i) => {{ t.tabIndex = i === 0 ? 0 : -1; }});
      tablist.addEventListener('keydown', (ev) => {{
        const cur = tabs.indexOf(document.activeElement);
        if (cur < 0) return;
        let next = -1;
        if (ev.key === 'ArrowRight') next = (cur + 1) % tabs.length;
        else if (ev.key === 'ArrowLeft') next = (cur - 1 + tabs.length) % tabs.length;
        else if (ev.key === 'Home') next = 0;
        else if (ev.key === 'End') next = tabs.length - 1;
        if (next >= 0) {{
          ev.preventDefault();
          selectTab(tabs[next], true);
        }}
      }});
    }}

    // IntersectionObserver fallback when scroll-driven animations are absent
    if (window.CSS && !CSS.supports('animation-timeline', 'scroll()') && 'IntersectionObserver' in window) {{
      const [first, last] = [tablist.firstElementChild, tablist.lastElementChild];
      const io = new IntersectionObserver(entries => {{
        for (const e of entries) {{
          tablist.classList.toggle(e.target === first ? 'more-start' : 'more-end', e.intersectionRatio < 1);
        }}
      }}, {{ root: tablist, threshold: 1, rootMargin: '1px' }});
      if (first && last) {{ io.observe(first); io.observe(last); }}
    }}

    // --- Base64 TypedArray helper for genuine offline INT8 SignVAE decoding ---
    function b64ToInt8(b64) {{
      const bin = atob(b64);
      const out = new Int8Array(bin.length);
      for (let i = 0; i < bin.length; i++) out[i] = (bin.charCodeAt(i) << 24) >> 24;
      return out;
    }}
    function b64ToFloat32(b64) {{
      const bin = atob(b64);
      const u8 = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
      return new Float32Array(u8.buffer);
    }}

    const VAE = (() => {{
      const v = SNAP.vae_int8;
      return {{
        W: v.width, H: v.height, hid: v.hidden, lat: v.latent,
        qw: b64ToInt8(v.qw_b64), sw: b64ToFloat32(v.sw_b64), b: b64ToFloat32(v.b_b64),
        qv: b64ToInt8(v.qv_b64), sv: b64ToFloat32(v.sv_b64), c: b64ToFloat32(v.c_b64),
        qw4: b64ToInt8(v.qw4_b64), sw4: v.sw4, qv4: b64ToInt8(v.qv4_b64), sv4: v.sv4
      }};
    }})();

    function decodeVaeLocal(z, matrixInt4 = false) {{
      const h = new Float32Array(VAE.hid);
      for (let i = 0; i < VAE.hid; i++) {{
        let acc = 0;
        const scaleW = matrixInt4 ? VAE.sw4 : VAE.sw[i];
        const wArr = matrixInt4 ? VAE.qw4 : VAE.qw;
        const base = i * 4;
        for (let j = 0; j < 4; j++) acc += (wArr[base + j] * scaleW) * z[j];
        h[i] = Math.tanh(acc + VAE.b[i]);
      }}
      const out = new Float32Array(VAE.W * VAE.H);
      for (let p = 0; p < out.length; p++) {{
        let acc = 0;
        const scaleV = matrixInt4 ? VAE.sv4 : VAE.sv[p];
        const vArr = matrixInt4 ? VAE.qv4 : VAE.qv;
        const base = p * VAE.hid;
        for (let i = 0; i < VAE.hid; i++) acc += (vArr[base + i] * scaleV) * h[i];
        out[p] = 1.0 / (1.0 + Math.exp(-(acc + VAE.c[p])));
      }}
      return out;
    }}

    function paintGrayscale(canvas, pixels, w, h) {{
      const ctx = canvas.getContext('2d');
      const sx = canvas.width / w, sy = canvas.height / h;
      for (let r = 0; r < h; r++) {{
        for (let c = 0; c < w; c++) {{
          const v = Math.max(0, Math.min(255, Math.round(pixels[r * w + c] * 255)));
          ctx.fillStyle = `rgb(${{v}},${{Math.min(255, Math.round(v*1.04))}},${{Math.min(255, Math.round(v*1.12))}})`;
          ctx.fillRect(c * sx, r * sy, Math.ceil(sx), Math.ceil(sy));
        }}
      }}
    }}

    let latestVaePixels = new Float32Array(320);
    function updateLocalVae() {{
      const z = [0, 1, 2, 3].map(i => parseFloat(document.getElementById('z' + i).value));
      z.forEach((val, i) => {{ document.getElementById('lz' + i).textContent = val.toFixed(2); }});
      const r8 = decodeVaeLocal(z, false);
      const m4 = decodeVaeLocal(z, true);
      latestVaePixels = r8;
      paintGrayscale(document.getElementById('vae-r8-canvas'), r8, 20, 16);
      paintGrayscale(document.getElementById('vae-m4-canvas'), m4, 20, 16);
      let mse = 0;
      for (let i = 0; i < 320; i++) mse += (r8[i] - m4[i]) ** 2;
      const rmse = Math.sqrt(mse / 320);
      document.getElementById('vae-metrics').textContent =
        `Decoded 4->64->320 CompactSignVAE (real trained Int8Array weights)\n` +
        `z = [${{z.map(x => x.toFixed(2)).join(', ')}}] | Matrix-INT4 vs Row-INT8 RMSE distortion = ${{rmse.toFixed(5)}}`;
    }}
    ['z0', 'z1', 'z2', 'z3'].forEach(id => document.getElementById(id).addEventListener('input', updateLocalVae));
    document.getElementById('btn-export-obj').addEventListener('click', () => {{
      const lines = ['# SONAPSE-SUPERMIX-AION NanoForge Neural Heightfield (.obj)', 'o AionSignSurface'];
      for (let r = 0; r < 16; r++) {{
        for (let c = 0; c < 20; c++) {{
          const x = ((c / 19) - 0.5) * 2.0;
          const z = ((r / 15) - 0.5) * 1.6;
          const y = latestVaePixels[r * 20 + c] * 0.55;
          lines.push(`v ${{x.toFixed(5)}} ${{y.toFixed(5)}} ${{z.toFixed(5)}}`);
        }}
      }}
      for (let r = 0; r < 15; r++) {{
        for (let c = 0; c < 19; c++) {{
          const i0 = r * 20 + c + 1, i1 = i0 + 1, i2 = i0 + 20, i3 = i2 + 1;
          lines.push(`f ${{i0}} ${{i2}} ${{i1}}`, `f ${{i1}} ${{i2}} ${{i3}}`);
        }}
      }}
      const blob = new Blob([lines.join('\n') + '\n'], {{ type: 'text/plain' }});
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'aion_nanoforge_surface.obj';
      a.click();
    }});

    // --- Populate Interventions & Connectome Explorer ---
    const intTbody = document.getElementById('interventions-tbody');
    (SNAP.interventions || []).forEach(it => {{
      const tr = document.createElement('tr');
      tr.innerHTML = `<th scope="row">[${{it.idx}}] ${{it.name}}</th><td>${{it.extra_macs}}</td><td>${{it.extra_mem_bytes}}</td><td>${{it.description}}</td>`;
      intTbody.appendChild(tr);
    }});

    const optSel = document.getElementById('opt-pop');
    optSel.innerHTML = `<option value="-1">None (Natural Chemotaxis)</option>` +
      SNAP.connectome_28pop.populations.map((p, i) => `<option value="${{i}}">[${{i}}] ${{p}}</option>`).join('');

    function drawConnectomeGraph(activations = null) {{
      const cv = document.getElementById('connectome-canvas');
      const ctx = cv.getContext('2d');
      ctx.fillStyle = '#090e17';
      ctx.fillRect(0, 0, cv.width, cv.height);
      const pops = SNAP.connectome_28pop.populations;
      const N = pops.length;
      const coords = pops.map((_, i) => {{
        const ang = (2 * Math.PI * i) / N - Math.PI / 2;
        return [cv.width * 0.5 + Math.cos(ang) * 195, cv.height * 0.5 + Math.sin(ang) * 118];
      }});
      for (const e of SNAP.connectome_28pop.edges) {{
        const [x1, y1] = coords[e.src], [x2, y2] = coords[e.dst];
        ctx.strokeStyle = e.w > 0 ? 'rgba(61, 214, 140, 0.36)' : 'rgba(255, 107, 107, 0.42)';
        ctx.lineWidth = Math.min(3, Math.max(0.8, Math.abs(e.w)));
        ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2); ctx.stroke();
      }}
      pops.forEach((name, i) => {{
        const [x, y] = coords[i];
        const act = activations ? Math.min(1, Math.max(0, activations[i])) : 0.25;
        ctx.fillStyle = `rgb(${{Math.round(45 + 180*act)}}, ${{Math.round(115 + 120*act)}}, 255)`;
        ctx.beginPath(); ctx.arc(x, y, 5.5 + act * 3, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = '#cfd9e8';
        ctx.font = '10px system-ui, sans-serif';
        ctx.fillText(name.slice(0, 10), x - 18, y - 9);
      }});
    }}

    async function runConnectomeSim() {{
      const stim = parseInt(optSel.value, 10);
      const lesion = parseFloat(document.getElementById('opt-lesion').value);
      if (LIVE_ONLINE) {{
        const r = await fetch(`/api/connectome?stim_pop=${{stim}}&lesion=${{lesion}}`);
        const d = await r.json();
        drawConnectomeGraph();
        document.getElementById('connectome-out').textContent =
          `[LIVE LIF] Biological fitness=${{d.biological_episode.fitness}} (min_food_dist=${{d.biological_episode.min_food_dist}}, spikes=${{d.biological_episode.total_spikes}})\n` +
          `[1-NULL]   Maslov-Sneppen fitness=${{d.maslov_sneppen_null_episode.fitness}} | lesion=${{lesion}}`;
        return;
      }}
      // Genuine offline 28-population LIF integration in Float32Array
      const N = SNAP.connectome_28pop.populations.length;
      const v = new Float32Array(N);
      const rates = new Float32Array(N);
      let spikes = 0;
      for (let t = 0; t < 70; t++) {{
        const syn = new Float32Array(N);
        syn[0] = 1.25; syn[1] = 0.95;
        if (stim >= 0) syn[stim] += 1.6;
        for (let ei = 0; ei < SNAP.connectome_28pop.edges.length; ei++) {{
          if (lesion > 0 && ((ei * 7) % 10) / 10 < lesion) continue;
          const e = SNAP.connectome_28pop.edges[ei];
          syn[e.dst] += e.w * rates[e.src];
        }}
        for (let i = 0; i < N; i++) {{
          v[i] = 0.78 * v[i] + 0.22 * syn[i];
          if (v[i] > 0.65) {{ rates[i] = 1.0; v[i] = 0.1; spikes++; }}
          else {{ rates[i] = Math.max(0, Math.tanh(v[i])); }}
        }}
      }}
      drawConnectomeGraph(rates);
      document.getElementById('connectome-out').textContent =
        `[OFFLINE JS LIF] 70-step 28-population circuit integration complete | total_spikes=${{spikes}} | lesion=${{lesion}}`;
    }}
    document.getElementById('btn-run-connectome').addEventListener('click', runConnectomeSim);

    // --- Populate Evidence, E01 & Family Tables ---
    function renderEvidenceTables(receipts) {{
      const e01 = receipts.E01_metacontrol_confirmatory || receipts.E01_metacontrol_pilot || receipts.E01_metacontrol_smoke || {{}};
      const e01Body = document.getElementById('e01-tbody');
      e01Body.innerHTML = '';
      (e01.summary_table || []).forEach(r => {{
        const tr = document.createElement('tr');
        tr.innerHTML = `<th scope="row">${{r.name}}</th><td>${{r.classification}}</td>` +
          `<td>${{(r.mixed_success_mean*100).toFixed(1)}}% &plusmn; ${{(r.mixed_success_std*100).toFixed(1)}}%</td>` +
          `<td>${{(r.clean_success_mean*100).toFixed(1)}}%</td><td>${{(r.ood_four_rooms_mean*100).toFixed(1)}}%</td>` +
          `<td>${{Math.round(r.mean_macs_per_episode)}}</td>`;
        e01Body.appendChild(tr);
      }});

      const fam = (receipts.model_family_accounting || {{}}).tiers || ((receipts.E17_flagship_integration || {{}}).exported_model_family || {{}}).tiers || {{}};
      const famBody = document.getElementById('family-tbody');
      famBody.innerHTML = '';
      Object.entries(fam).forEach(([tier, d]) => {{
        const tr = document.createElement('tr');
        tr.innerHTML = `<th scope="row">${{tier}}</th><td>${{d.format || 'packaged'}}</td><td>${{d.total_package_bytes}}</td>` +
          `<td>${{d.ceiling_bytes}}</td><td>${{d.resident_weight_heap_s4_bytes ?? 'N/A'}}</td><td>${{d.within_ceiling ? 'PASS' : 'FAIL'}}</td>`;
        famBody.appendChild(tr);
      }});

      const ledgerRecords = (receipts.ledger || {{}}).records || [];
      const empirical = new Set(['Independently reproduced', 'Internally measured', 'Inconclusive', 'Contradictory', 'Failed']);
      const led = ledgerRecords.filter(rec => empirical.has(rec.classification));
      const ledBody = document.getElementById('ledger-tbody');
      ledBody.innerHTML = '';
      led.forEach(rec => {{
        const tr = document.createElement('tr');
        const values = [rec.record_id || rec.claim_id, rec.experiment_id, rec.classification, rec.claim || rec.summary];
        values.forEach((value, i) => {{
          const cell = document.createElement(i === 0 ? 'th' : 'td');
          if (i === 0) cell.scope = 'row';
          cell.textContent = value ?? 'Not recorded';
          tr.appendChild(cell);
        }});
        ledBody.appendChild(tr);
      }});

      const e00 = receipts.E00_historical_reproduction || {{}};
      const kpis = [
        ['Audited Upstream Dependencies', SNAP.dependency_count || 'pending'],
        ['Verified PICO-1 Params', (e00.pico1_teacher_audit || {{}}).verified_tensor_parameters || 'pending'],
        ['Empirical Ledger Records', led.length],
        ['E01 Active Profile', e01.profile || 'pending']
      ];
      document.getElementById('arch-kpis').innerHTML = kpis.map(([l, v]) =>
        `<div class="kpi"><span class="label">${{l}}</span><span class="val">${{v}}</span></div>`
      ).join('');
    }}

    // --- Embodied Env & Counterfactual Microscope (Live API) ---
    ['noise', 'drop', 'lag'].forEach(k => {{
      const el = document.getElementById('env-' + k);
      el.addEventListener('input', () => {{ document.getElementById('lbl-' + k).textContent = el.value; }});
    }});

    function drawEnvState(st) {{
      const cv = document.getElementById('env-canvas');
      const ctx = cv.getContext('2d');
      const G = st.grid.length;
      const cell = cv.width / G;
      const colors = {{ wall: '#273449', empty: '#0d1522', resource: '#2dd4bf', hazard: '#f43f5e', agent: '#facc15' }};
      for (let r = 0; r < G; r++) {{
        for (let c = 0; c < G; c++) {{
          ctx.fillStyle = colors[st.grid[r][c]] || '#0d1522';
          ctx.fillRect(c * cell + 1, r * cell + 1, cell - 2, cell - 2);
        }}
      }}
      document.getElementById('env-telemetry').textContent =
        `t=${{st.step}}/${{st.max_steps}} | pos=(${{st.pos}}) | collected=${{st.collected}}/${{st.total_resources}} | hazards=${{st.hazard_hits}} | reward=${{st.total_reward}}\n` +
        `action=${{st.last_action || 'RESET'}} | chosen_interventions=${{JSON.stringify(st.chosen_arm_names)}} | frame_dropped=${{st.frame_dropped}}\n` +
        `extra_MACs=${{st.extra_macs_spent}}/${{st.episode_mac_budget}}`;

      document.getElementById('sentinel-bars').textContent =
        st.sentinel_hypotheses.map((h, i) => `${{h.padEnd(18)}} : ${{(st.sentinel_posterior[i]*100).toFixed(1)}}%`).join('\n');

      const vBody = document.getElementById('live-v-tbody');
      vBody.innerHTML = '';
      st.utility_table.forEach(u => {{
        const tr = document.createElement('tr');
        tr.innerHTML = `<th scope="row">[${{u.idx}}] ${{u.name}}</th><td>${{u.pred_dU}}</td><td>${{u.net_V}}</td><td>${{u.uncertainty_std}}</td><td>${{u.extra_macs}}</td>`;
        vBody.appendChild(tr);
      }});
    }}

    async function postJson(url, payload) {{
      const r = await fetch(url, {{ method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify(payload) }});
      return r.json();
    }}

    document.getElementById('btn-env-reset').addEventListener('click', async () => {{
      if (!LIVE_ONLINE) return;
      const st = await postJson('/api/env/reset', {{
        seed: parseInt(document.getElementById('env-seed').value, 10),
        regime: document.getElementById('env-regime').value,
        noise_p: parseFloat(document.getElementById('env-noise').value),
        dropout_p: parseFloat(document.getElementById('env-drop').value),
        lag: parseInt(document.getElementById('env-lag').value, 10)
      }});
      drawEnvState(st);
    }});
    document.getElementById('btn-env-step').addEventListener('click', async () => {{
      if (!LIVE_ONLINE) return;
      drawEnvState(await postJson('/api/env/step', {{}}));
    }});
    document.getElementById('btn-env-auto').addEventListener('click', async () => {{
      if (!LIVE_ONLINE) return;
      for (let k = 0; k < 10; k++) {{
        const st = await postJson('/api/env/step', {{}});
        drawEnvState(st);
        if (st.done) break;
      }}
    }});

    document.getElementById('btn-run-cf').addEventListener('click', async () => {{
      if (!LIVE_ONLINE) return;
      const d = await postJson('/api/counterfactual', {{
        arms: [0, 1, 2, 3, 5, 6, 10, 11, 15],
        horizon: parseInt(document.getElementById('cf-horizon').value, 10)
      }});
      const tb = document.getElementById('cf-tbody');
      tb.innerHTML = '';
      d.branches.forEach(b => {{
        const tr = document.createElement('tr');
        tr.innerHTML = `<th scope="row">[${{b.arm}}] ${{b.name}}</th><td>${{b.discounted_return}}</td><td>${{b.delta_U_vs_arm0}}</td>` +
          `<td>${{b.extra_macs}}</td><td>${{b.extra_mem_bytes}}</td><td>${{b.hazard_hits}}</td><td>${{b.actions.join(' -> ')}}</td>`;
        tb.appendChild(tr);
      }});
    }});

    // --- Training Workbench ---
    document.getElementById('btn-run-train').addEventListener('click', async () => {{
      const out = document.getElementById('train-out');
      if (!LIVE_ONLINE) {{
        out.textContent = 'Offline mode: run `python -m aion serve` to execute real PyTorch backpropagation & counterfactual rollouts.';
        return;
      }}
      out.textContent = 'Running genuine CPU training job...';
      const d = await postJson('/api/train', {{
        task: document.getElementById('tr-task').value,
        epochs: parseInt(document.getElementById('tr-epochs').value, 10),
        episodes: parseInt(document.getElementById('tr-eps').value, 10),
        lr: parseFloat(document.getElementById('tr-lr').value)
      }});
      const cv = document.getElementById('train-canvas');
      const ctx = cv.getContext('2d');
      ctx.fillStyle = '#090e17'; ctx.fillRect(0, 0, cv.width, cv.height);
      const curve = d.loss_curve || [];
      if (curve.length > 0) {{
        const mn = Math.min(...curve), mx = Math.max(...curve, mn + 1e-5);
        ctx.strokeStyle = '#4cc2ff'; ctx.lineWidth = 2.5; ctx.beginPath();
        curve.forEach((val, idx) => {{
          const x = 24 + (idx / Math.max(1, curve.length - 1)) * (cv.width - 48);
          const y = cv.height - 24 - ((val - mn) / (mx - mn)) * (cv.height - 48);
          if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }});
        ctx.stroke();
      }}
      out.textContent = JSON.stringify(d, null, 2);
    }});

    // --- Compression Lab ---
    document.getElementById('btn-run-compress').addEventListener('click', async () => {{
      const out = document.getElementById('compress-out');
      if (!LIVE_ONLINE) {{
        out.textContent = 'Offline mode: see measured E12/E13 & Model Family tables, or run `python -m aion serve` for live PIC2 + C99 serialization.';
        return;
      }}
      const d = await postJson('/api/compress', {{
        bits: parseInt(document.getElementById('cmp-bits').value, 10),
        scale_mode: document.getElementById('cmp-scale').value
      }});
      out.textContent = JSON.stringify(d, null, 2);
    }});

    // --- SPADE Synthesis ---
    document.getElementById('btn-run-spade').addEventListener('click', async () => {{
      const out = document.getElementById('spade-out');
      if (!LIVE_ONLINE) {{
        out.textContent = 'Offline mode: CompactSignVAE runs locally in Int8Array; start `python -m aion serve` for live PyTorch SPADE U-Net synthesis.';
        return;
      }}
      const d = await postJson('/api/generate', {{
        z: [0, 1, 2, 3].map(i => parseFloat(document.getElementById('z' + i).value)),
        species: parseInt(document.getElementById('sp-species').value, 10),
        palette: parseInt(document.getElementById('sp-palette').value, 10),
        wings_scale: parseFloat(document.getElementById('sp-wings').value),
        export_3d: true
      }});
      const cv = document.getElementById('spade-canvas');
      const ctx = cv.getContext('2d');
      const rgb = d.spade_rgb_16x16x3;
      const s = cv.width / 16;
      for (let r = 0; r < 16; r++) {{
        for (let c = 0; c < 16; c++) {{
          const [cr, cg, cb] = rgb[r][c].map(v => Math.round(v * 255));
          ctx.fillStyle = `rgb(${{cr}},${{cg}},${{cb}})`;
          ctx.fillRect(c * s, r * s, Math.ceil(s), Math.ceil(s));
        }}
      }}
      out.textContent = JSON.stringify({{ row_int8_rmse: d.row_int8_rmse, matrix_int4_rmse: d.matrix_int4_rmse, mesh_export: d.mesh_export }}, null, 2);
    }});

    // --- Rhizome & AXIOM ---
    function orderedTripodFold(a0, b0, c0) {{
      const sp = x => Math.log1p(Math.exp(Math.max(-20, Math.min(20, x))));
      const a = sp(a0), b = sp(b0), c = sp(c0 - 1.5);
      const ab = Math.abs(a - b);
      const survIdx = a > b ? 0 : (b > a ? 1 : -1);
      if (c > ab) return [0, 0, +(c - ab).toFixed(4)];
      if (ab > c && survIdx >= 0) {{
        const out = [0, 0, 0];
        out[survIdx] = +(ab - c).toFixed(4);
        return out;
      }}
      return [0, 0, 0];
    }}

    document.getElementById('btn-run-rhizome').addEventListener('click', async () => {{
      const e1 = document.getElementById('rh-e1').value.trim();
      const v1 = document.getElementById('rh-v1').value.trim();
      const e2 = document.getElementById('rh-e2').value.trim();
      const v2 = document.getElementById('rh-v2').value.trim();
      const q = document.getElementById('rh-q').value === 'e1' ? e1 : e2;
      if (LIVE_ONLINE) {{
        const d = await postJson('/api/language', {{ entity1: e1, value1: v1, entity2: e2, value2: v2, query_entity: q }});
        document.getElementById('rhizome-out').textContent = JSON.stringify({{
          context: d.context_tokens.join(' '),
          pointer_copy_gate_g: d.pointer_copy_gate_g,
          forced_choice_prediction: d.forced_choice_prediction,
          free_generation_prediction: d.free_generation_prediction,
          top_5: d.top_5_distribution
        }}, null, 2);
        return;
      }}
      const tripod = orderedTripodFold(e1.length * 0.3, v1.length * 0.25, q.length * 0.2);
      document.getElementById('rhizome-out').textContent =
        `[OFFLINE JS 3-RAY TRIPOD] folded_ray=${{JSON.stringify(tripod)}} (at most 1 non-zero ray survivor)\n` +
        `Connect 'python -m aion serve' for live trained RhizomeLanguageAndCopyModel distribution.`;
    }});

    document.getElementById('btn-run-axiom').addEventListener('click', async () => {{
      const init = parseInt(document.getElementById('ax-init').value, 10) || 1;
      const ratios = document.getElementById('ax-ratios').value.split(',').map(s => parseInt(s.trim(), 10)).filter(n => !Number.isNaN(n));
      const budget = parseInt(document.getElementById('ax-budget').value, 10) || 100;
      if (LIVE_ONLINE) {{
        const d = await postJson('/api/language', {{ axiom_initial: init, axiom_ratios: ratios, axiom_budget: budget }});
        document.getElementById('axiom-out').textContent = JSON.stringify(d.axiom_exact_reasoning, null, 2);
        return;
      }}
      const t0 = performance.now();
      let val = init;
      for (const r of ratios) val *= r;
      const dtUs = ((performance.now() - t0) * 1000).toFixed(2);
      // Exact 0-1 knapsack DP
      const items = [[12, 25], [18, 40], [22, 50], [9, 19]];
      const dp = new Int32Array(41);
      for (const [cost, v] of items) {{
        for (let c = 40; c >= cost; c--) dp[c] = Math.max(dp[c], dp[c - cost] + v);
      }}
      document.getElementById('axiom-out').textContent =
        `[OFFLINE EXACT AXIOM] chain_product=${{val}} | within_budget(${{budget}})=${{val <= budget}} | elapsed=${{dtUs}} us | knapsack_opt_cap40=${{dp[40]}}`;
    }});

    // --- Initial Boot ---
    if (location.hash) {{
      const targetTab = document.getElementById(location.hash.slice(1));
      if (targetTab && tabs.includes(targetTab)) selectTab(targetTab, false);
    }}
    renderEvidenceTables(LIVE_RECEIPTS);
    updateLocalVae();
    drawConnectomeGraph();

    (async () => {{
      const badge = document.getElementById('backend-badge');
      if (location.protocol.startsWith('http')) {{
        try {{
          const r = await fetch('/api/status');
          if (r.ok) {{
            const st = await r.json();
            LIVE_ONLINE = true;
            badge.className = 'badge online';
            badge.textContent = `LIVE BACKEND (${{st.hardware.architecture.toUpperCase()}} • ${{st.checkpoint_source}})`;
            const evR = await fetch('/api/evidence');
            if (evR.ok) {{
              const evD = await evR.json();
              LIVE_RECEIPTS = evD.receipts || LIVE_RECEIPTS;
              renderEvidenceTables(LIVE_RECEIPTS);
            }}
            const envSt = await postJson('/api/env/reset', {{ seed: 40005, regime: 'mixed_corruption' }});
            drawEnvState(envSt);
            return;
          }}
        }} catch (_) {{}}
      }}
      badge.className = 'badge offline';
      badge.textContent = 'OFFLINE STANDALONE JS MODE (run `python -m aion serve` for live PyTorch/C99)';
      document.getElementById('btn-run-train').disabled = true;
    }})();
  }})();
  </script>
</body>
</html>
"""


def _build_focused_subapp_html(title: str, subtitle: str, target_tab_id: str, description: str) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <title>{title} — SONAPSE-SUPERMIX-AION</title>
  <style>{SHARED_CSS}</style>
</head>
<body>
  <header class="topbar">
    <div>
      <h1 class="brand-title">{title}</h1>
      <p class="brand-sub">{subtitle}</p>
    </div>
    <a href="../observatory/index.html#{target_tab_id}" class="btn" style="text-decoration:none;">Open Unified Observatory Workbench</a>
  </header>
  <main class="shell">
    <div class="card">
      <h3>{title}</h3>
      <p>{description}</p>
      <p>Launch the full interactive offline/online workbench directly in <a href="../observatory/index.html" style="color:var(--accent);font-weight:600;">applications/observatory/index.html</a> or serve live with <code>python -m aion serve</code>.</p>
    </div>
  </main>
</body>
</html>
"""


def build_observatory_applications(workspace: str | Path = ".") -> dict[str, Any]:
    root = Path(workspace)
    snapshot = _collect_compact_snapshot(root)
    snap_json = json.dumps(snapshot, separators=(",", ":"), ensure_ascii=False).replace("</script>", "<\\/script>")

    obs_path = root / "applications/observatory/index.html"
    obs_path.parent.mkdir(parents=True, exist_ok=True)
    obs_html = _build_main_observatory_html(snap_json)
    obs_path.write_text(obs_html, encoding="utf-8")

    subapps = [
        (
            root / "applications/embodied_lab/index.html",
            "AION Embodied & Connectome Lab",
            "AION-SENTINEL v3 Multi-Hypothesis Perception + 28-Population Drosophila LIF Connectome",
            "tab-embodied",
            "Dedicated entrypoint for partially observable multimodal navigation, noise/dropout/lag controls, virtual optogenetics, and state-cloned counterfactual rollouts.",
        ),
        (
            root / "applications/generative_studio/index.html",
            "AION NanoForge Generative Studio",
            "Packed Row-INT8 CompactSignVAE (4->64->320), Conditional SPADE U-Net, and Wavefront .OBJ / glTF 2.0 Exports",
            "tab-gen",
            "Dedicated entrypoint for ultra-compact neural latent generation, matrix-INT4 vs row-INT8 visual distortion auditing, and 3D mesh export.",
        ),
        (
            root / "applications/language_lab/index.html",
            "AION Rhizome & AXIOM Reasoning Studio",
            "Ordered 3-Ray Metric-Tree Neural Arithmetic, Learned Contextual Pointer Copying, and Exact AXIOM Solvers",
            "tab-lang",
            "Dedicated entrypoint separating forced-choice recognition from unrestricted generation alongside deterministic neuro-symbolic unit-chain and constraint solvers.",
        ),
    ]
    for path, title, sub, tab_id, desc in subapps:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_build_focused_subapp_html(title, sub, tab_id, desc), encoding="utf-8")

    return {
        "observatory_html": "applications/observatory/index.html",
        "observatory_bytes": len(obs_html.encode("utf-8")),
        "embedded_receipts": len(snapshot["receipts"]),
    }
