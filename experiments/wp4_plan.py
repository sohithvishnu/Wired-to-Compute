"""RQ5: how short can the building plan be, and does it work in another brain?

    .venv/bin/python experiments/wp4_plan.py levels [copies] [workers]
    .venv/bin/python experiments/wp4_plan.py transfer [copies] [workers]
    .venv/bin/python experiments/wp4_plan.py report

The null model N6 keeps only which cell types connect on which side, and it has
the long routes, the poor trained steering and the untrained abilities of the
real brain (wp4_ladder.py). In network science such a table of groups is a
stochastic block model. Two questions follow.

levels    How coarse can the table be? The neurons are sorted into fewer and fewer
          groups: cell types merged by the likeness of their wiring (Ward's method
          on the shares of input and output that every type exchanges with every
          other), down to 3,000, 1,000, 300, 100 and 30 groups on each side; or
          super class and side; or the side alone. As in N6, links trade receivers
          only inside a pair of groups, so every neuron keeps its number of links.
transfer  Is the table alone enough, and does the table of the other brain do as
          well? A new network is drawn from the table without looking at any
          neuron: every link of the plan's brain picks a random sender and a random
          receiver of the right type and side among the cells of the receiving
          brain. If a type has more cells here than there, each cell still gets the
          same number of links. Weights come along with the links; the sign is the
          usual one of the sending type. Only types and sides that both brains have
          take part (94-95% of the neurons, 88-90% of the links). For comparison:
          the real wiring among the same cells, and N1.

Length of a description, in bits, after Peixoto (2014, Phys. Rev. X 4:011047):
the table costs log2 of the number of ways to spread E links over B x B pairs of
groups, plus the sizes of the groups; what the table leaves open is log2 of the
number of simple networks with these counts. The number of links of every neuron
is kept at every level and not counted.

Every network takes all tests of wp4_ladder.py. Predictions:
notes/wp3_wp4_plan.md, items 52-57. Outputs: results/wp4_plan_groups.csv.gz (the
group of every type), wp4_plan_bits.csv, wp4_plan_levels.csv and
wp4_plan_transfer.csv. Both steps are resumable; BRAIN=male makes the male brain
the subject of `levels` and the receiver of `transfer`.
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse.linalg import svds
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import wp2  # noqa: E402  (also puts src/ on the path)
import wp4_ladder as ladder  # noqa: E402
from eye import Eye  # noqa: E402
from networks import Network  # noqa: E402
from nullmodels import sample  # noqa: E402
from spatial import swap_alike  # noqa: E402
from wp4_innate import run_all  # noqa: E402
from wp4_twobrains import load  # noqa: E402

GROUPS, BITS = "wp4_plan_groups.csv.gz", "wp4_plan_bits.csv"
LEVELS, TRANSFER = "wp4_plan_levels.csv", "wp4_plan_transfer.csv"
SIZES = (30, 100, 300, 1000, 3000)
NAMES = ("sides only", "super class", *(f"{s} groups" for s in SIZES))
SIDES = ("left", "right", "center")


# --------------------------------------------------------------- coarser plans

def type_names(nodes):
    """The cell type of every neuron, named as in spatial.blueprint."""
    label = nodes.cell_type.fillna(nodes.hemibrain_type)
    return label.fillna("untyped " + nodes.super_class.fillna("?") + " " + nodes.region.fillna("?")).astype(str)


def merge_types(net, sizes=SIZES, dimensions=64):
    """Merge cell types that send to and hear from the same types; one column per number of groups."""
    code, names = pd.factorize(type_names(net.nodes))
    n = len(names)
    links = sparse.csr_matrix((np.ones(len(net.edges)), (code[net.edges.pre], code[net.edges.post])), shape=(n, n))
    shares = []
    for m in (links, links.T.tocsr()):
        total = np.asarray(m.sum(axis=1)).ravel()
        # the square root of a share: Euclidean distance is then the Hellinger distance of two profiles
        shares.append((sparse.diags(1 / np.where(total > 0, total, 1)) @ m).sqrt())
    k = min(dimensions, n - 1)
    u, s, _ = svds(sparse.hstack(shares).tocsr(), k=k, v0=np.random.default_rng(0).random(n))
    tree = linkage(u * s, "ward")
    table = pd.DataFrame({"type": names, "neurons": np.bincount(code)})
    for size in sizes:
        table[f"{size} groups"] = fcluster(tree, size, "maxclust")
    return table


def group_table():
    path = wp2.OUT / GROUPS
    if not path.exists():
        merge_types(wp2.setup()[0]).to_csv(path, index=False)
    return pd.read_csv(path, dtype={"type": str}, keep_default_na=False)


def groups(net, level, table=None):
    """The group of every neuron: a number for (merged type or class, side)."""
    nodes = net.nodes
    if level == "sides only":
        kind = pd.Series("all", index=nodes.index)
    elif level == "super class":
        kind = nodes.super_class.fillna("?")
    elif level == "cell types":
        kind = type_names(nodes)
    else:
        table = group_table() if table is None else table
        kind = type_names(nodes).map(table.set_index("type")[level]).astype(str)
    return pd.factorize(kind + "|" + nodes.side.fillna("?"))[0].astype(np.int64)


def coarse(net, code, seed):
    """Links trade receivers inside every pair of groups; as N6, with other groups."""
    pre, post = net.edges.pre.to_numpy(), net.edges.post.to_numpy()
    new, _ = swap_alike(pre, post, code[pre] * (code.max() + 1) + code[post], np.random.default_rng(seed))
    return Network(net.nodes, net.edges.assign(post=new))


def bits(net, code):
    """How long the plan is, and how much it leaves open (both in megabits)."""
    def choose(n, k):
        return (gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)) / np.log(2)

    pre, post = code[net.edges.pre], code[net.edges.post]
    size, b, e = np.bincount(code).astype(float), code.max() + 1, len(net.edges)
    pair, count = np.unique(pre * b + post, return_counts=True)
    first, second = pair // b, pair % b
    room = size[first] * size[second] - np.where(first == second, size[first], 0)  # no neuron links to itself
    return {"groups": int(b), "pairs_with_links": len(pair), "links": e,
            "plan_mbit": (choose(float(b) ** 2 + e - 1, e) + choose(net.n - 1.0, b - 1.0)) / 1e6,
            "left_open_mbit": choose(np.maximum(room, count), count).sum() / 1e6}


def evaluate_level(job):
    level, seed = job
    net, _, _ = wp2.setup()
    row = {"family": level, "seed": seed} | ladder.measure(net if level == "real" else coarse(net, groups(net, level), seed))
    return ([row],), ladder.summary(row)


# --------------------------------------------------- the plan of the other brain

def place(nodes):
    """Type and side of every neuron, or nan where one of them is unknown."""
    label = nodes.cell_type.fillna(nodes.hemibrain_type)
    return (label.astype(object) + "|" + nodes.side.astype(object)).where(label.notna() & nodes.side.isin(SIDES))


@lru_cache(maxsize=1)
def both():
    """Both brains without the types and sides that only one of them has, and the names of the rest."""
    nets = {b: load(b) for b in ("female", "male")}
    where = {b: place(net.nodes) for b, net in nets.items()}
    names = sorted(set(where["female"].dropna()) & set(where["male"].dropna()))
    index, out = pd.Index(names), {}
    for b, net in nets.items():
        code = index.get_indexer(where[b])
        out[b] = net.subnetwork(code >= 0), code[code >= 0].astype(np.int64)
    return out, names


@lru_cache(maxsize=1)
def receiver():
    """In place of wp2.setup(): the cells of this brain that belong to a shared type, their eye and outputs."""
    net, _ = both()[0][wp2.BRAIN]
    return net, Eye(net), np.flatnonzero(net.nodes.super_class == "descending")


def usual_sign(net, code, b):
    """The sign that most links of every group have."""
    sign = net.edges.sign.to_numpy()
    votes = np.stack([np.bincount(code[net.edges.pre], sign == s, b) for s in (-1, 0, 1)])
    return votes.argmax(axis=0) - 1


def draw(plan, plan_code, nodes, code, seed, rounds=100):
    """A network on `nodes` drawn from the table of `plan`; returns it and the share of links with no room."""
    rng, b, e = np.random.default_rng(seed), max(plan_code.max(), code.max()) + 1, plan.edges
    here, there = np.bincount(code, minlength=b), np.bincount(plan_code, minlength=b)
    first, second = plan_code[e.pre], plan_code[e.post]
    wanted = here[second] / there[second]  # as many links per receiving cell as in the plan's brain
    copies = np.floor(wanted + rng.random(len(e))).astype(int)
    link = np.repeat(np.arange(len(e)), copies)
    first, second = first[link], second[link]
    order = np.argsort(code, kind="stable")  # the members of every group, one group after the other
    start = np.r_[0, np.cumsum(here)][:-1]

    def member(group):
        return order[start[group] + (rng.random(len(group)) * here[group]).astype(int)]

    pre, post, n = member(first), member(second), len(nodes)
    for _ in range(rounds):
        key = pre.astype(np.int64) * n + post
        by_key = np.argsort(key, kind="stable")
        bad = pre == post
        bad[by_key[1:][key[by_key[1:]] == key[by_key[:-1]]]] = True
        if not bad.any():
            break
        pre[bad], post[bad] = member(first[bad]), member(second[bad])
    keep = ~bad  # groups that are full (say one cell to one cell) cannot take more
    return Network(nodes, pd.DataFrame({"pre": pre[keep], "post": post[keep], "weight": e.weight.to_numpy()[link][keep],
                                        "sign": usual_sign(plan, plan_code, b)[first][keep].astype(np.int8)})), bad.mean()


def evaluate_transfer(job):
    family, seed = job
    wp2.setup = receiver  # for every job of this step, so nothing has to be put back
    brains = both()[0]
    net, code = brains[wp2.BRAIN]
    other = "male" if wp2.BRAIN == "female" else "female"
    full = 0.0
    if family == "real":
        this = net
    elif family == "N1":
        this = sample(net, "N1", seed)
    else:
        this, full = draw(*brains[wp2.BRAIN if family == "own plan" else other], net.nodes, code, seed)
    row = {"family": family, "seed": seed, "cells": wp2.BRAIN, "links": len(this.edges), "no_room": full} | ladder.measure(this)
    return ([row],), f"{len(this.edges)} links, " + ladder.summary(row)


# ---------------------------------------------------------------------- report

def report():
    names = list(ladder.PROPERTIES)
    with pd.option_context("display.width", 220, "display.float_format", "{:.3g}".format):
        path = wp2.OUT / LEVELS
        if path.exists():
            data = pd.concat([pd.read_csv(path), pd.read_csv(wp2.OUT / ladder.RESULTS).query("family in ('N2', 'N6')").replace(
                {"family": {"N2": "no plan (N2)", "N6": "cell types"}})])
            data = data[~((data.family == "real") & data.duplicated(["family", "seed"]))]
            mean = data.groupby("family")[names].mean()
            order = [f for f in ("no plan (N2)", *NAMES, "cell types", "real") if f in mean.index]
            back = (mean - mean.loc["no plan (N2)"]) / (mean.loc["real"] - mean.loc["no plan (N2)"])
            print("coarser and coarser plans\n", mean.loc[order].T.to_string())
            print("\nshare of the real value that is back (N2 = 0, real = 1)\n", back.loc[order].T.round(2).to_string())
            print("\nlength of the plan\n", pd.read_csv(wp2.OUT / BITS).to_string(index=False))
        path = wp2.OUT / TRANSFER
        if path.exists():
            data = pd.read_csv(path)
            print(f"\nbuilt on the cells of the {wp2.BRAIN} brain\n",
                  data.groupby("family")[["links", "no_room", *names]].agg("mean").T.to_string())


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "report"
    copies, workers = (int(a) for a in (sys.argv[2:4] + ["3", "8"][len(sys.argv[2:4]):]))
    if command == "levels":
        real, table = wp2.setup()[0], group_table()
        lengths = [{"level": level} | bits(real, groups(real, level, table)) for level in (*NAMES, "cell types")]
        wp2.save_table(lengths, wp2.OUT / BITS)
        print(pd.DataFrame(lengths).round(3).to_string(index=False), flush=True)
        wp2.FAMILIES = NAMES
        run_all(evaluate_level, (LEVELS,), copies, workers)
    elif command == "transfer":
        wp2.FAMILIES = ("own plan", "other plan", "N1")
        run_all(evaluate_transfer, (TRANSFER,), copies, workers)
    else:
        report()
