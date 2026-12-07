"""D1 (signed multi-scale networks) and D3 (visual-to-motor subnetwork)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import breadth_first_order

DATA = Path(__file__).resolve().parent.parent / "data"

PHOTORECEPTORS = ("R1-6", "R7", "R8")
COLUMNAR = ("L1", "L2", "L3", "L4", "L5", "Mi1", "Tm3")

# Sign of a link, by the sender's predicted transmitter. Modulatory
# transmitters and unknowns get 0: the link exists but drives no activity.
NT_SIGN = {"acetylcholine": 1, "gaba": -1, "glutamate": -1}


@dataclass
class Network:
    nodes: pd.DataFrame  # one row per node; row number = matrix index
    edges: pd.DataFrame  # pre, post (indices), weight (synapses), sign

    @property
    def n(self) -> int:
        return len(self.nodes)

    def matrix(self, signed: bool = True) -> sparse.csr_matrix:
        """W[i, j] is the link from j (sender) to i (receiver)."""
        value = self.edges.weight.to_numpy(np.float32)
        if signed:
            value = value * self.edges.sign.to_numpy(np.float32)
        return sparse.csr_matrix(
            (value, (self.edges.post, self.edges.pre)), shape=(self.n, self.n))

    def subnetwork(self, keep: np.ndarray) -> "Network":
        new = np.full(self.n, -1)
        new[keep] = np.arange(keep.sum())
        e = self.edges[keep[self.edges.pre] & keep[self.edges.post]].copy()
        e["pre"], e["post"] = new[e.pre], new[e.post]
        return Network(self.nodes[keep].reset_index(drop=True),
                       e.reset_index(drop=True))


@lru_cache(maxsize=1)
def _raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    conn = pd.read_feather(
        DATA / "proofread_connections_783.feather",
        columns=["pre_pt_root_id", "post_pt_root_id", "neuropil", "syn_count"])
    ann = pd.read_csv(DATA / "Supplemental_file1_neuron_annotations.tsv",
                      sep="\t", low_memory=False)
    return conn, ann


@lru_cache(maxsize=1)
def _pairs() -> pd.DataFrame:
    """Synapses per neuron pair, summed over brain regions."""
    conn, _ = _raw()
    return (conn.groupby(["pre_pt_root_id", "post_pt_root_id"], sort=False)
            .syn_count.sum().reset_index())


@lru_cache(maxsize=1)
def _main_region() -> pd.Series:
    """The neuropil holding most of each neuron's input and output synapses."""
    conn, _ = _raw()
    both = pd.concat([
        conn[[col, "neuropil", "syn_count"]].rename(columns={col: "root_id"})
        for col in ("pre_pt_root_id", "post_pt_root_id")])
    total = both.groupby(["root_id", "neuropil"], observed=True).syn_count.sum()
    best = total.reset_index().sort_values("syn_count", kind="stable")
    return best.drop_duplicates("root_id", keep="last").set_index("root_id").neuropil


def neuron_network(threshold: int = 5, glutamate_sign: int = -1) -> Network:
    pairs = _pairs()
    pairs = pairs[pairs.syn_count >= threshold]
    ids = np.union1d(pairs.pre_pt_root_id, pairs.post_pt_root_id)

    _, ann = _raw()
    nodes = ann.set_index("root_id").reindex(ids)[[
        "super_class", "cell_class", "cell_type", "hemibrain_type", "side",
        "top_nt", "pos_x", "pos_y", "pos_z", "ito_lee_hemilineage"]]
    nodes["region"] = _main_region().reindex(ids).astype(str)
    nodes = nodes.reset_index(names="root_id")

    sign = nodes.top_nt.map({**NT_SIGN, "glutamate": glutamate_sign}).fillna(0)
    # Photoreceptors release histamine (inhibitory); the classifier, which
    # has no histamine class, mislabels them.
    sign[nodes.cell_type.isin(PHOTORECEPTORS)] = -1

    pre = np.searchsorted(ids, pairs.pre_pt_root_id)
    edges = pd.DataFrame({
        "pre": pre,
        "post": np.searchsorted(ids, pairs.post_pt_root_id),
        "weight": pairs.syn_count.to_numpy(),
        "sign": sign.to_numpy(np.int8)[pre],
    })
    return Network(nodes, edges)


def coarse_network(net: Network, by: str) -> Network:
    """Merge neurons into cell types or regions.

    A merged link's weight is the total synapse count and its sign is that of
    the net (excitatory minus inhibitory) count.
    """
    if by == "cell_type":
        label = (net.nodes.cell_type.fillna(net.nodes.hemibrain_type)
                 .fillna("untyped_" + net.nodes.root_id.astype(str)))
    else:
        label = net.nodes[by]
    code, names = pd.factorize(label)
    e = pd.DataFrame({
        "pre": code[net.edges.pre], "post": code[net.edges.post],
        "weight": net.edges.weight,
        "net": net.edges.weight * net.edges.sign.astype(np.int64)})
    e = e.groupby(["pre", "post"], sort=False)[["weight", "net"]].sum().reset_index()
    e["sign"] = np.sign(e.pop("net")).astype(np.int8)
    return Network(pd.DataFrame({by: names, "size": np.bincount(code)}), e)


def reachable(adjacency: sparse.csr_matrix, sources: np.ndarray) -> np.ndarray:
    """Mask of nodes reachable from `sources`; adjacency[i, j] means i -> j."""
    n = adjacency.shape[0]
    # One extra node linked to every source turns this into a single search.
    row = sparse.csr_matrix(
        (np.ones(len(sources)), (np.zeros(len(sources)), sources)), shape=(1, n))
    graph = sparse.bmat([[adjacency, sparse.csr_matrix((n, 1))],
                         [row, None]], format="csr")
    mask = np.zeros(n + 1, bool)
    mask[breadth_first_order(graph, n, return_predecessors=False)] = True
    return mask[:n]


def visual_to_motor(net: Network) -> Network:
    """D3: neurons the eye reaches that can also reach a descending neuron."""
    eye = np.flatnonzero(net.nodes.cell_type.isin(PHOTORECEPTORS + COLUMNAR))
    out = np.flatnonzero(net.nodes.super_class == "descending")
    incoming = net.matrix(signed=False)  # [post, pre]
    keep = reachable(incoming.T.tocsr(), eye) & reachable(incoming, out)
    return net.subnetwork(keep)
