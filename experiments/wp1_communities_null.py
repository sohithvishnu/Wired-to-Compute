"""Do shuffled networks' communities match anatomy as well as the real ones?

Leiden (modularity, resolution 1) on the real network and on N1, N3 samples.
"""

import random

import igraph as ig
import numpy as np
import pandas as pd
from sklearn.metrics import normalized_mutual_info_score as nmi

from wp1 import OUT, real, sample

SEEDS = 5


def main():
    net = real()
    rows = []
    for family, seed in [("real", 0)] + [(f, s) for f in ("N1", "N3") for s in range(SEEDS)]:
        x = net if family == "real" else sample(net, family, seed)
        random.seed(seed)
        graph = ig.Graph(x.n, np.column_stack([x.edges.pre, x.edges.post]), directed=True,
                         edge_attrs={"weight": x.edges.weight.tolist()})
        graph = graph.as_undirected(combine_edges="sum")
        part = graph.community_leiden(objective_function="modularity",
                                      weights="weight", n_iterations=5)
        member = np.array(part.membership)
        row = {"family": family, "seed": seed, "communities": len(part),
               "modularity": graph.modularity(part.membership, weights="weight")}
        for name, column in (("region", "region"), ("lineage", "ito_lee_hemilineage")):
            known = net.nodes[column].notna().to_numpy()
            row[f"nmi_{name}"] = nmi(net.nodes[column][known], member[known])
        rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / "communities_null.csv", index=False)
        print(row, flush=True)
    print(pd.DataFrame(rows).drop(columns="seed").groupby("family").mean().to_string())


if __name__ == "__main__":
    main()
