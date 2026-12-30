"""The real 3D shapes of the neurons that matter most for steering, for the pictures.

    .venv/bin/python data/neuron_shapes.py

Needs the internet, and experiments/wp3_damage.py must have run for the brain in
question (results/wp3_neurons.csv.gz, results/male/wp3_neurons.csv.gz). Fetches

* the skeletons of the inner neurons with the largest effect on the turn command
  (0.1% of all), of the 40 outputs with the largest effect, and of the neurons on
  the route drawn by experiments/portraits.py;
* the outlines of the female brain, the male brain and the male nerve cord.

About 400 MB pass through the network, but only a reduced copy is kept: every
neuron as the set of 0.2 um cells it runs through, with its thickness there.
Outputs: data/cache/shapes_female.npz, shapes_male.npz (together about 50 MB) and
data/cache/outline_*.npz (3 MB). Neurons that are already there are not fetched
again.

Sources (all public): FlyWire v783 skeletons (Dorkenwald et al. 2024), male CNS
v1.0 skeletons (Berg et al. 2025), outlines from navis-flybrains.
"""

from __future__ import annotations

import gzip
import struct
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "cache"
FLYWIRE = "https://storage.googleapis.com/flywire_v141_m783/skeletons_mip_1/"
MALE = "https://storage.googleapis.com/flyem-male-cns/v1.0/segmentation/skeletons-malecns/skeletons-highres-precomputed/"
OUTLINES = "https://raw.githubusercontent.com/navis-org/navis-flybrains/main/flybrains/meshes/"
MESHES = {"female": "FLYWIRE.ply", "male": "JRCFIB2022M_brain.ply", "male_cord": "JRCFIB2022M_vnc.ply"}
CELL_NM = 200
OUTPUTS = 40
MASK = 0xFFFFFFFF


def murmur(key: int) -> int:
    """The low 64 bits of murmurhash3_x86_128 of an 8-byte number: tells which bundle holds a neuron."""
    def turn(x, r):
        return ((x << r) | (x >> (32 - r))) & MASK

    def mix(h):
        h = (h ^ h >> 16) * 0x85EBCA6B & MASK
        h = (h ^ h >> 13) * 0xC2B2AE35 & MASK
        return h ^ h >> 16

    k1, k2 = struct.unpack("<II", struct.pack("<Q", key))
    h1 = turn(k1 * 0x239B961B & MASK, 15) * 0xAB0E9789 & MASK
    h2 = turn(k2 * 0xAB0E9789 & MASK, 16) * 0x38B34AE5 & MASK
    h = [h1 ^ 8, h2 ^ 8, 8, 8]
    for step in range(2):
        h[0] = sum(h) & MASK
        h[1:] = [(v + h[0]) & MASK for v in h[1:]]
        if step == 0:
            h = [mix(v) for v in h]
    return h[0] | h[1] << 32


def fetch(url: str, start: int | None = None, stop: int | None = None) -> bytes:
    headers = {} if start is None else {"Range": f"bytes={start}-{stop - 1}"}
    for attempt in range(4):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60).read()
        except OSError:
            if attempt == 3:
                raise


def unpack(data: bytes):
    """Points (nm), links and radii of a skeleton in neuroglancer's format."""
    points, links = struct.unpack("<II", data[:8])
    at = 8 + 12 * points
    xyz = np.frombuffer(data, "<f4", 3 * points, 8).reshape(-1, 3)
    pairs = np.frombuffer(data, "<u4", 2 * links, at).reshape(-1, 2)
    rest = at + 8 * links
    radius = np.frombuffer(data, "<f4", points, rest) if len(data) >= rest + 4 * points else np.full(points, 50, "<f4")
    return xyz, pairs, radius


def female_skeleton(neuron: int):
    code = murmur(neuron)
    half, bundle = code & 1, f"{FLYWIRE}{code >> 1 & 0xFFFF:04x}.shard"
    start, stop = struct.unpack("<QQ", fetch(bundle, 16 * half, 16 * half + 16))
    index = np.frombuffer(gzip.decompress(fetch(bundle, 32 + start, 32 + stop)), "<u8").reshape(3, -1)
    at = np.flatnonzero(np.cumsum(index[0]) == neuron)
    if not len(at):
        return None
    k = at[0]
    first = 32 + int(index[1][:k + 1].sum() + index[2][:k].sum())
    return unpack(gzip.decompress(fetch(bundle, first, first + int(index[2][k]))))


def male_skeleton(neuron: int):
    try:
        return unpack(fetch(f"{MALE}{neuron}"))
    except urllib.error.HTTPError:
        return None


def reduce(skeleton) -> np.ndarray:
    """The 0.2 um cells a neuron runs through: x, y, z and the largest radius there (in 20 nm)."""
    xyz, pairs, radius = skeleton
    a, b = xyz[pairs[:, 0]].astype(np.float64), xyz[pairs[:, 1]].astype(np.float64)
    pieces = np.maximum(np.ceil(np.linalg.norm(b - a, axis=1) / (CELL_NM / 2)), 1).astype(int)
    which = np.repeat(np.arange(len(pairs)), pieces)
    along = (np.arange(len(which)) - np.repeat(np.cumsum(pieces) - pieces, pieces)) / pieces[which]
    cells = np.floor((a[which] + (b - a)[which] * along[:, None]) / CELL_NM).astype(np.int64)
    thick = np.minimum(radius[pairs[:, 0]][which] / 20, 65535).astype(np.int64)
    low = cells.min(axis=0)
    size = cells.max(axis=0) - low + 1
    key = np.ravel_multi_index((cells - low).T, size)
    order = np.lexsort((-thick, key))
    first = np.r_[True, np.diff(key[order]) != 0]
    keep = order[first]
    return np.column_stack([cells[keep], thick[keep]]).astype(np.uint16)


def wanted(brain: str) -> list[int]:
    table = pd.read_csv(ROOT / "results" / ("male" if brain == "male" else "") / "wp3_neurons.csv.gz")
    inner = table[table.role == "inner"]
    chosen = list(inner.nlargest(round(0.001 * len(inner)), "effect").root_id)
    chosen += list(table[table.role == "output"].nlargest(OUTPUTS, "effect").root_id)
    route = ROOT / "results" / ("male" if brain == "male" else "") / "portrait_route.csv"
    if route.exists():
        chosen += list(pd.read_csv(route).root_id)
    return list(dict.fromkeys(int(i) for i in chosen))


def shapes(brain: str) -> dict[int, np.ndarray]:
    """Every stored neuron of one brain: cells it runs through, with thickness."""
    path = CACHE / f"shapes_{brain}.npz"
    if not path.exists():
        return {}
    with np.load(path) as f:
        return {int(i): part for i, part in zip(f["ids"], np.split(f["cells"], f["starts"][1:]))}


def outline(name: str):
    """Corners (nm) and triangles of a brain outline."""
    path = CACHE / f"outline_{name}.npz"
    if not path.exists():
        data = fetch(OUTLINES + MESHES[name])
        head, body = data.split(b"end_header\n", 1)
        count = {line.split()[1]: int(line.split()[2]) for line in head.decode().splitlines() if line.startswith("element")}
        corners = np.frombuffer(body, "<f4", 3 * count["vertex"]).reshape(-1, 3)
        faces = np.frombuffer(body, np.dtype([("n", "u1"), ("v", "<u4", 3)]), count["face"], corners.nbytes)["v"]
        np.savez_compressed(path, corners=corners, faces=faces)
    with np.load(path) as f:
        return f["corners"], f["faces"]


def main():
    for name in MESHES:
        corners, faces = outline(name)
        print(f"outline {name}: {len(faces)} triangles, from {corners.min(0).round()} to {corners.max(0).round()}")
    for brain, load in (("female", female_skeleton), ("male", male_skeleton)):
        have = shapes(brain)
        todo = [i for i in wanted(brain) if i not in have]
        print(f"{brain}: {len(have)} neurons there, {len(todo)} to fetch", flush=True)
        with ThreadPoolExecutor(6) as pool:
            for k, (neuron, skeleton) in enumerate(zip(todo, pool.map(load, todo)), 1):
                if skeleton is None:
                    print(f"  no shape for {neuron}")
                    continue
                have[neuron] = reduce(skeleton)
                if k % 20 == 0:
                    print(f"  {k}/{len(todo)}", flush=True)
        if todo and have:
            parts = list(have.values())
            np.savez_compressed(CACHE / f"shapes_{brain}.npz", ids=np.array(list(have), np.int64), cells=np.concatenate(parts),
                                starts=np.cumsum([0] + [len(p) for p in parts[:-1]]))


if __name__ == "__main__":
    sys.exit(main())
