"""D7: the female and the male brain side by side, cell type by cell type.

    .venv/bin/python experiments/wp4_twobrains.py

The two brains come from different animals, sexes, microscopes and teams. The
male annotation names the matching FlyWire cell type for most neurons, so both
visual-to-motor networks can be merged into the same cell types and compared.

1. Wiring. Do the same types connect, and as strongly? Strength is the share
   of the receiving type's input synapses. The female brain is compared with
   the male one half by half (left with left, right with right), so that the
   yardstick is fair: the left against the right half of one and the same
   brain, which is as alike as two samples of one animal get. For chance, the
   type names of the senders are shuffled within their super class.
2. Weak spots. Are the cell types whose silencing would hurt steering most
   (wp3_damage.py `neurons`, run in both brains) the same ones?

Outputs: results/male/wp4_matched_types.csv (one row per shared type) and
results/male/wp4_matched_summary.csv.
"""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse, stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

OUT = ROOT / "results" / "male"
CACHE = ROOT / "data" / "cache"
STRONG = 0.02  # a link between types that gives at least 2% of the receiver's input


def load(brain):
    path = CACHE / f"{'male_' if brain == 'male' else ''}visual_to_motor_5.pkl"
    if not path.exists():  # wp2.setup() builds it
        subprocess.run([sys.executable, "-c", "import wp2; wp2.setup()"], check=True,
                       cwd=ROOT / "experiments", env=os.environ | {"BRAIN": brain})
    return pickle.loads(path.read_bytes())


def input_shares(net, label, names, receivers=None):
    """names x names matrix: share of the receiving type's input that a sending type gives."""
    code = pd.Index(names).get_indexer(label)
    pre, post = net.edges.pre.to_numpy(), net.edges.post.to_numpy()
    keep = code[post] >= 0
    if receivers is not None:
        keep &= receivers[post]
    total = np.bincount(code[post[keep]], net.edges.weight.to_numpy(float)[keep], len(names))
    keep &= code[pre] >= 0
    m = sparse.csr_matrix((net.edges.weight.to_numpy(float)[keep], (code[post[keep]], code[pre[keep]])),
                          shape=(len(names), len(names)))
    return (sparse.diags(1 / np.where(total > 0, total, 1)) @ m).tocsr()


def agreement(a, b):
    """How alike two wiring diagrams are (names x names matrices of input shares)."""
    size = np.sqrt(a.multiply(a).sum(axis=1).A1 * b.multiply(b).sum(axis=1).A1)
    profile = np.divide(a.multiply(b).sum(axis=1).A1, size, out=np.full(len(size), np.nan), where=size > 0)
    a, b = a.tocoo(), b.tocoo()
    n = a.shape[0]
    x = pd.Series(a.data, index=a.row.astype(np.int64) * n + a.col)
    y = pd.Series(b.data, index=b.row.astype(np.int64) * n + b.col)
    both = pd.concat([x, y], axis=1).fillna(0)
    either = both[(both > STRONG).any(axis=1)]
    strong = both > STRONG
    return {"type pairs": len(either), "similarity of a type's inputs (median cosine)": np.nanmedian(profile),
            "strong in both, of strong in either": strong.all(axis=1).sum() / strong.any(axis=1).sum(),
            "also present in the other": (either > 0).all(axis=1).mean(),
            "correlation of strength": np.corrcoef(either[0], either[1])[0, 1],
            "rank correlation": stats.spearmanr(either[0], either[1]).statistic}


def main():
    nets = {brain: load(brain) for brain in ("female", "male")}
    labels = {brain: net.nodes.cell_type.fillna(net.nodes.hemibrain_type).to_numpy() for brain, net in nets.items()}
    counts = {brain: pd.Series(label).value_counts() for brain, label in labels.items()}
    names = sorted(set(counts["female"].index) & set(counts["male"].index))
    covered = {brain: np.isin(labels[brain], names).mean() for brain in nets}
    print(f"{len(names)} cell types in both brains; they hold {covered['female']:.0%} of the female "
          f"and {covered['male']:.0%} of the male neurons")
    sizes = pd.DataFrame({b: counts[b].reindex(names) for b in nets})
    print(f"neurons per type: correlation of logs {np.corrcoef(np.log(sizes.female), np.log(sizes.male))[0, 1]:.3f}")

    half = {(brain, s): input_shares(nets[brain], labels[brain], names, nets[brain].nodes.side.to_numpy() == s)
            for brain in nets for s in ("left", "right")}
    rng = np.random.default_rng(0)
    group = nets["female"].nodes.assign(label=labels["female"]).groupby("label").super_class.agg(
        lambda s: s.mode()[0]).reindex(names)
    order = np.arange(len(names))
    for members in group.groupby(group).indices.values():
        order[members] = members[rng.permutation(len(members))]
    rows = {"female against male, left halves": agreement(half["female", "left"], half["male", "left"]),
            "female against male, right halves": agreement(half["female", "right"], half["male", "right"]),
            "left against right, female": agreement(half["female", "left"], half["female", "right"]),
            "left against right, male": agreement(half["male", "left"], half["male", "right"]),
            "chance: female, senders shuffled": agreement(half["female", "left"], half["female", "right"][:, order])}
    summary = pd.DataFrame(rows).T
    summary.insert(0, "shared types", len(names))
    print(summary.round(3).to_string())

    table = sizes.rename(columns=lambda b: f"neurons_{b}")
    table["super_class"] = group
    effects = {"female": ROOT / "results" / "wp3_types.csv", "male": OUT / "wp3_types.csv"}
    if all(p.exists() for p in effects.values()):
        for brain, path in effects.items():
            table[f"effect_{brain}"] = pd.read_csv(path).drop_duplicates("type").set_index("type").effect.reindex(names)
        d = table.dropna(subset=["effect_female", "effect_male"])
        d = d[(d.effect_female > 0) & (d.effect_male > 0)]
        r = stats.spearmanr(d.effect_female, d.effect_male)
        summary["rank correlation of the types' importance"] = [r.statistic] * 2 + [np.nan] * 3
        top = {b: set(d[f"effect_{b}"].nlargest(50).index) for b in nets}
        shared = len(top["female"] & top["male"])
        print(f"importance for steering of {len(d)} types: rank correlation {r.statistic:.2f}; "
              f"{shared} of the 50 most important types are the same (by chance {2500 / len(d):.1f})")
        print("most important in both:", ", ".join(sorted(top["female"] & top["male"],
                                                          key=lambda t: -d.effect_female[t] * d.effect_male[t])[:25]))
        summary["shared among the top 50"] = [shared] * 2 + [np.nan] * 3
    table.to_csv(OUT / "wp4_matched_types.csv", index_label="type", float_format="%.6g")
    summary.to_csv(OUT / "wp4_matched_summary.csv", index_label="comparison")


if __name__ == "__main__":
    main()
