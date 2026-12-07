"""WP1: structure against chance.

    .venv/bin/python experiments/wp1.py [nulls|degrees|communities|sensitivity|report]
"""

import random
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import metrics                                    # noqa: E402
from networks import neuron_network               # noqa: E402
from nullmodels import sample, simple             # noqa: E402

OUT = ROOT / "results"
SEEDS = 20
SENSITIVITY_SEEDS = 5
WORKERS = 4
# which statistics each family can change
TOPOLOGY = ("N0", "N1", "N3")
SIGNED = ("N1", "N2", "N3", "N4")


@lru_cache(maxsize=2)
def real(threshold=5, glutamate=-1):
    return simple(neuron_network(threshold, glutamate))


def one(job):
    threshold, glutamate, family, seed, kinds = job
    net = real(threshold, glutamate)
    if family != "real":
        net = sample(net, family, seed)
    row = {"threshold": threshold, "glutamate": glutamate, "family": family, "seed": seed}
    for kind in kinds:
        row.update(getattr(metrics, kind)(net))
    return row


def kinds_for(family):
    return tuple(k for k, fams in (("topology", TOPOLOGY), ("signed", SIGNED))
                 if family == "real" or family in fams)


def run(jobs, path):
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = []
        for row in pool.map(one, jobs):
            rows.append(row)
            pd.DataFrame(rows).to_csv(path, index=False)
            print(path.name, len(rows), "/", len(jobs), row["family"], row["seed"], flush=True)


def nulls():
    jobs = [(5, -1, "real", 0, kinds_for("real"))]
    jobs += [(5, -1, f, s, kinds_for(f))
             for f in ("N0", "N1", "N2", "N3", "N4") for s in range(SEEDS)]
    run(jobs, OUT / "structure_nulls.csv")


def sensitivity():
    jobs = []
    for threshold, glutamate in ((3, -1), (10, -1), (20, -1), (5, 1)):
        for family in ("real", "N1", "N2", "N3", "N4"):
            if glutamate == 1:
                kinds = ("signed",)  # topology does not depend on signs
            else:
                kinds = kinds_for(family)
            if not kinds:
                continue
            seeds = [0] if family == "real" else range(SENSITIVITY_SEEDS)
            jobs += [(threshold, glutamate, family, s, kinds) for s in seeds]
    run(jobs, OUT / "structure_sensitivity.csv")


def degrees():
    net = real()
    e, n = net.edges, net.n
    series = {
        "out_degree": np.bincount(e.pre, minlength=n),
        "in_degree": np.bincount(e.post, minlength=n),
        "out_strength": np.bincount(e.pre, e.weight, n).astype(int),
        "in_strength": np.bincount(e.post, e.weight, n).astype(int),
        "link_weight": e.weight.to_numpy(),
    }
    rows = []
    figure, axes = plt.subplots(1, len(series), figsize=(18, 3.5), sharey=True)
    for axis, (name, values) in zip(axes, series.items()):
        rows += [{"quantity": name, **r} for r in metrics.degree_fits(values)]
        v = np.sort(values[values > 0])
        axis.loglog(v, 1 - np.arange(len(v)) / len(v))
        axis.set(title=name, xlabel="x")
        print("fitted", name, flush=True)
    axes[0].set_ylabel("P(X >= x)")
    figure.tight_layout()
    figure.savefig(ROOT / "figures" / "degree_ccdf.png", dpi=150)
    pd.DataFrame(rows).to_csv(OUT / "degree_fits.csv", index=False)


def communities():
    import igraph as ig
    from sklearn.metrics import normalized_mutual_info_score as nmi

    random.seed(0)  # igraph draws from Python's generator
    net = real()
    e = net.edges
    graph = ig.Graph(net.n, np.column_stack([e.pre, e.post]), directed=True,
                     edge_attrs={"weight": e.weight.tolist()})
    und = graph.as_undirected(combine_edges="sum")
    labels = {"region": net.nodes.region, "lineage": net.nodes.ito_lee_hemilineage,
              "super_class": net.nodes.super_class, "cell_class": net.nodes.cell_class}

    def score(method, resolution, partition):
        member = np.array(partition.membership)
        row = {"method": method, "resolution": resolution, "communities": len(partition),
               "modularity_undirected": und.modularity(member.tolist(), weights="weight")}
        for name, label in labels.items():
            known = label.notna().to_numpy()
            row[f"nmi_{name}"] = nmi(label[known], member[known])
        rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / "communities.csv", index=False)
        print(row, flush=True)

    rows = []
    for r in (0.5, 1.0, 2.0):
        score("louvain", r, und.community_multilevel(weights="weight", resolution=r))
        score("leiden", r, und.community_leiden(
            objective_function="modularity", weights="weight", resolution=r,
            n_iterations=5))
    score("infomap", np.nan, graph.community_infomap(edge_weights="weight", trials=1))


def report():
    for source, name in (("structure_nulls", "structure_summary"),
                         ("structure_sensitivity", "structure_sensitivity_summary")):
        data = pd.read_csv(OUT / f"{source}.csv")
        keys = ["threshold", "glutamate", "family", "seed"]
        rows = []
        for (t, g), block in data.groupby(["threshold", "glutamate"]):
            truth = block[block.family == "real"].iloc[0]
            for family, group in block[block.family != "real"].groupby("family"):
                for stat in data.columns.drop(keys):
                    x = group[stat].dropna()
                    if not len(x) or pd.isna(truth[stat]):
                        continue
                    mean, std = x.mean(), x.std()
                    p = (1 + min((x >= truth[stat]).sum(), (x <= truth[stat]).sum())) / (1 + len(x))
                    rows.append({"threshold": t, "glutamate": g, "statistic": stat,
                                 "null": family, "real": truth[stat], "null_mean": mean,
                                 "null_std": std, "ratio": truth[stat] / mean if mean else np.nan,
                                 "z": (truth[stat] - mean) / std if std > 1e-12 * abs(mean) else np.nan,
                                 "p_two_sided": min(1, 2 * p), "samples": len(x)})
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)


if __name__ == "__main__":
    for step in sys.argv[1:] or ["degrees", "communities", "nulls", "sensitivity", "report"]:
        globals()[step]()
