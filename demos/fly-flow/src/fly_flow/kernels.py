"""T4/T5 motion-detector kernels read from the FlyWire connectome.

For every T4 (ON) and T5 (OFF) neuron we take its presynaptic partners among the input types
of the motion pathway, look up each partner's eye column (column_assignment.csv.gz,
Matsliah et al. 2024), and measure where that input type sits relative to the T4/T5's own
column. Averaged over all neurons of a subtype (T4a..d, T5a..d) this gives, per input type:

    offset (dx, dy) in columns, synapse weight, sign (from its transmitter)

That spatial asymmetry is what the connectome contributes: it is what makes T4a prefer one
direction and T4b the opposite. The temporal side (which inputs are fast or slow, ON or OFF)
is not in a wiring diagram and comes from physiology (ASSUMED table in motion.py).

Controls, built on the same edge list:
  rewired  inside every (input type -> subtype) block the presynaptic ends of the edges are
           permuted: every neuron keeps its in- and out-degree and synapse counts in that
           block, but which Mi4 talks to which T4 is scrambled.
  random   presynaptic neuron drawn uniformly from all input neurons of any type (signs
           travel with the neuron, so the excitatory/inhibitory ratio is kept on average).

    uv run python -m fly_flow.kernels            # writes kernels_{connectome,rewired,random}.json
"""

from __future__ import annotations

import json
import sys
from importlib import resources
from pathlib import Path

import numpy as np

T4_INPUTS = ("Mi1", "Tm3", "Mi4", "Mi9")
T5_INPUTS = ("Tm1", "Tm2", "Tm4", "Tm9")
SUBTYPES = tuple(f"{p}{s}" for p in ("T4", "T5") for s in "abcd")
VARIANTS = ("connectome", "rewired", "random")
MIN_SYN = 3  # ignore edges weaker than this (FlyWire false-positive floor)
INHIBITORY_NT = {"gaba", "glutamate"}


def _load(data_dir: Path):
    import pandas as pd
    from flybrain_data.build import load_annotations, load_edges

    ann = load_annotations(data_dir / "Supplemental_file1_neuron_annotations.tsv")
    col = pd.read_csv(data_dir / "extra" / "column_assignment.csv.gz")
    types = set(T4_INPUTS + T5_INPUTS + SUBTYPES)
    ann = ann[ann.cell_type.isin(types)]
    col = col[col.type.isin(types)].set_index("root_id")[["x", "y"]]
    ids = np.intersect1d(ann.root_id.to_numpy(), col.index.to_numpy())
    e = load_edges(data_dir / "proofread_connections_783.feather", ids)
    e = e.groupby(["pre_pt_root_id", "post_pt_root_id"], as_index=False).syn_count.sum()
    e = e[e.syn_count >= MIN_SYN]
    ctype = ann.set_index("root_id").cell_type
    sign = ann.set_index("root_id").top_nt.str.lower().isin(INHIBITORY_NT).map({True: -1, False: 1})
    e["pre_type"] = ctype.reindex(e.pre_pt_root_id).to_numpy()
    e["post_type"] = ctype.reindex(e.post_pt_root_id).to_numpy()
    e = e[e.post_type.isin(SUBTYPES)]
    e = e[[(pt in (T4_INPUTS if po.startswith("T4") else T5_INPUTS)) for pt, po in
           zip(e.pre_type, e.post_type, strict=True)]].reset_index(drop=True)
    return e, col, sign, ctype


def control(e, variant: str, rng: np.random.Generator):
    if variant == "connectome":
        return e
    e = e.copy()
    if variant == "rewired":
        for _, idx in e.groupby(["pre_type", "post_type"]).groups.items():
            idx = np.asarray(idx)
            e.loc[idx, "pre_pt_root_id"] = rng.permutation(e.loc[idx, "pre_pt_root_id"].to_numpy())
    elif variant == "random":
        pool = e.pre_pt_root_id.unique()
        e["pre_pt_root_id"] = rng.choice(pool, size=len(e))
    else:
        raise ValueError(variant)
    return e


def kernels_from_edges(e, col, sign, ctype) -> dict:
    """{subtype: {input_type: {"dx","dy","w","sign","n"}}} averaged over neurons of the subtype."""
    e = e.copy()
    e["pre_type"] = ctype.reindex(e.pre_pt_root_id).to_numpy()  # random variant changes types
    pre = col.reindex(e.pre_pt_root_id).to_numpy(float)
    post = col.reindex(e.post_pt_root_id).to_numpy(float)
    e["dx"], e["dy"] = pre[:, 0] - post[:, 0], pre[:, 1] - post[:, 1]
    e["wdx"], e["wdy"] = e.dx * e.syn_count, e.dy * e.syn_count
    # per post neuron and input type: synapse-weighted mean offset, total synapses
    g = e.groupby(["post_type", "post_pt_root_id", "pre_type"])[["wdx", "wdy", "syn_count"]].sum()
    g["dx"], g["dy"] = g.wdx / g.syn_count, g.wdy / g.syn_count
    n_post = e.groupby("post_type").post_pt_root_id.nunique()
    out: dict = {}
    for (st, it), sub in g.groupby(level=["post_type", "pre_type"]):
        out.setdefault(st, {})[it] = {
            "dx": round(float(sub.dx.median()), 3),
            "dy": round(float(sub.dy.median()), 3),
            "w": round(float(sub.syn_count.sum() / n_post[st]), 2),  # synapses per T4/T5
            "sign": _SIGNS.get(it, 1),
            "n": int(len(sub)),
        }
    return out


_SIGNS: dict[str, int] = {}  # filled by build(): majority transmitter sign per input type


def build(data_dir: Path | None = None, out_dir: Path | None = None, seed: int = 0) -> dict:
    from flybrain_data.download import default_data_dir

    data_dir = Path(data_dir) if data_dir else default_data_dir()
    out_dir = Path(out_dir) if out_dir else Path(str(resources.files("fly_flow"))) / "kernels"
    out_dir.mkdir(parents=True, exist_ok=True)
    e, col, sign, ctype = _load(data_dir)
    # one sign per input type: the majority transmitter of the type (Dale's law per type)
    for t in T4_INPUTS + T5_INPUTS:
        s = sign[ctype[ctype == t].index.intersection(sign.index)]
        _SIGNS[t] = int(np.sign(s.mean()) or 1)
    rng = np.random.default_rng(seed)
    result = {}
    for v in VARIANTS:
        k = kernels_from_edges(control(e, v, rng), col, sign, ctype)
        k["_meta"] = {"variant": v, "seed": seed, "edges": int(len(e)), "min_syn": MIN_SYN,
                      "source": "FlyWire FAFB v783 + column_assignment (Matsliah 2024)"}
        (out_dir / f"kernels_{v}.json").write_text(json.dumps(k, indent=1))
        result[v] = k
    return result


if __name__ == "__main__":
    r = build(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
    for st in SUBTYPES:
        print(st, {it: (v["dx"], v["dy"], v["w"], v["sign"]) for it, v in r["connectome"][st].items()})
