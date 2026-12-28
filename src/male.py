"""D7: the male brain (male CNS v1.0) in the same form as the FlyWire network.

Needs `python3 data/download.py male` and then `data/male_regions.py`.

What differs from FlyWire, and what is done about it:

* The male data hold the brain and the nerve cord. Only synapses made in the
  brain count, and neurons of the nerve cord drop out with them.
* Cell types: the male annotation names the matching FlyWire type where one is
  known. That name is used first, so that both brains speak of the same types.
* Eye: every male Mi1 neuron carries the number of its column on the hexagonal
  grid of the medulla. The grid runs backwards along hex1 - hex2 and upwards
  along hex1 + hex2 on both sides (checked against the positions of the cell
  bodies), so no plane has to be fitted to positions as in FlyWire.
* Positions are the mean position of a neuron's synapses, not a marker point.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from networks import DATA, NT_SIGN, PHOTORECEPTORS, Network

ANNOTATIONS = "body-annotations-male-cns-v1.0-minconf-0.5.feather"
TRANSMITTERS = "body-neurotransmitters-male-cns-v1.0.feather"
SUPER_CLASS = {"descending_neuron": "descending", "ascending_neuron": "ascending",
               "ol_intrinsic": "optic", "cb_intrinsic": "central", "cb_motor": "motor",
               "cb_endocrine": "endocrine", "ol_sensory": "sensory", "cb_sensory": "sensory"}
SIDE = {"L": "left", "R": "right", "M": "center"}
FLYWIRE_VOXEL_UM = np.array([0.004, 0.004, 0.04])


def male_network(threshold: int = 5, glutamate_sign: int = -1) -> Network:
    pairs = pd.read_feather(DATA / "cache" / "male_pairs.feather")
    pairs = pairs[pairs.weight >= threshold]
    ids = np.union1d(pairs.pre, pairs.post)

    a = pd.read_feather(DATA / ANNOTATIONS).drop_duplicates("bodyId").set_index("bodyId").reindex(ids)
    nt = pd.read_feather(DATA / TRANSMITTERS, columns=["body", "consensus_nt"])
    own = pd.read_feather(DATA / "cache" / "male_neurons.feather").set_index("body").reindex(ids)
    side = a.somaSide.fillna(a.rootSide).fillna(a.instance.str.extract(r"_([LR])$")[0])
    position = own[["x_um", "y_um", "z_um"]].to_numpy() / FLYWIRE_VOXEL_UM  # same units as FlyWire
    column = a.assignedOlHex1.where(a.type == "Mi1"), a.assignedOlHex2.where(a.type == "Mi1")
    nodes = pd.DataFrame({
        "root_id": ids,
        "super_class": a.superclass.map(lambda s: SUPER_CLASS.get(s, s)).to_numpy(),
        "cell_class": a["class"].to_numpy(),
        "cell_type": a.flywireType.fillna(a.type).to_numpy(),
        "male_type": a.type.to_numpy(),
        "hemibrain_type": a.hemibrainType.to_numpy(),
        "side": side.map(SIDE).to_numpy(),
        "top_nt": nt.drop_duplicates("body").set_index("body").consensus_nt.reindex(ids).to_numpy(),
        "pos_x": position[:, 0], "pos_y": position[:, 1], "pos_z": position[:, 2],
        "region": own.region.astype(str).to_numpy(),
        "column_back": (column[0] - column[1]).to_numpy(float),
        "column_up": (column[0] + column[1]).to_numpy(float)})

    sign = nodes.top_nt.map({**NT_SIGN, "glutamate": glutamate_sign, "histamine": -1}).fillna(0)
    sign[nodes.cell_type.isin(PHOTORECEPTORS)] = -1  # histamine, as in FlyWire
    pre = np.searchsorted(ids, pairs.pre)
    return Network(nodes, pd.DataFrame({
        "pre": pre, "post": np.searchsorted(ids, pairs.post),
        "weight": pairs.weight.to_numpy(), "sign": sign.to_numpy(np.int8)[pre]}))
