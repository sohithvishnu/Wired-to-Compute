"""Where every male neuron and link lies, without storing the 3 GB synapse table.

    .venv/bin/python data/male_regions.py      # after `python3 data/download.py male`

FlyWire's connection table lists the brain region of every link. For the male
brain that is only written in the table of all 124 million single synapses.
This script reads the columns it needs over the network, piece by piece
(about 1 GB of traffic, some minutes), and keeps two small tables:

* cache/male_pairs.feather: synapses per neuron pair, brain only. The male
  data also hold the nerve cord, which FlyWire does not, so links made in the
  nerve cord, the neck and the nerves are left out.
* cache/male_neurons.feather: for every neuron the brain region that holds
  most of its synapses (as `_main_region` in src/networks.py), and the mean
  position of its synapses in the brain, in micrometres.
"""

from __future__ import annotations

import io
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa

URL = ("https://storage.googleapis.com/flyem-male-cns/v1.0/connectome-data/flat-connectome/"
       "syn-partners-male-cns-v1.0-minconf-0.5-traced-only.feather")
CACHE = Path(__file__).resolve().parent / "cache"
COLUMNS = ("body_pre", "body_post", "primary_post", "x_post", "y_post", "z_post")
VOXEL_UM = 0.008  # the male volume has cubic voxels of 8 nm
FIRST_OUTSIDE = "ANm"  # regions are listed brain first, then nerve cord and nerves
BRAIN_AGAIN = ("CentralBrain-unspecified", "Optic-unspecified(L)", "Optic-unspecified(R)")
THREADS, GROUP = 32, 30


class Remote(io.RawIOBase):
    """A file on a web server, read by byte ranges."""

    def __init__(self, url):
        self.url, self.at = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.length = int(r.headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = (0, self.at, self.length)[whence] + offset
        return self.at

    def read(self, n=-1):
        n = self.length - self.at if n is None or n < 0 else n
        if n == 0:
            return b""
        request = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.at}-{self.at + n - 1}"})
        for attempt in range(6):
            try:
                with urllib.request.urlopen(request, timeout=60) as r:
                    data = r.read()
                break
            except OSError:
                if attempt == 5:
                    raise
                time.sleep(2 ** attempt)
        self.at += len(data)
        return data


_own = threading.local()


def reader():
    """One reader per thread."""
    if not hasattr(_own, "reader"):
        remote = Remote(URL)
        names = pa.ipc.open_file(pa.PythonFile(remote, mode="r")).schema.names
        options = pa.ipc.IpcReadOptions(included_fields=[names.index(c) for c in COLUMNS])
        _own.reader = pa.ipc.open_file(pa.PythonFile(remote, mode="r"), options=options)
    return _own.reader


def inside_brain(names):
    first = names.index(FIRST_OUTSIDE)
    return np.array([k < first or n in BRAIN_AGAIN for k, n in enumerate(names)])


def add_up(keys, counts):
    """Sum the counts of equal keys."""
    unique, where = np.unique(keys, return_inverse=True)
    return unique, np.bincount(where, counts).astype(np.int64)


def summarise(numbers, bodies):
    """Pair counts, region counts and position sums of a group of batches."""
    keys, regional = [], []
    position = np.zeros((len(bodies), 4))
    for k in numbers:
        b = reader().get_batch(k)
        table = {name: b.column(name) for name in COLUMNS}
        names = table["primary_post"].dictionary.to_pylist()
        region = table["primary_post"].indices.to_numpy(zero_copy_only=False).astype(np.int64)
        keep = inside_brain(names)[region]
        region = region[keep]
        pre, post = (np.searchsorted(bodies, table[c].to_numpy()[keep]) for c in ("body_pre", "body_post"))
        keys.append(pre * len(bodies) + post)
        where = np.stack([table[c].to_numpy()[keep] for c in ("x_post", "y_post", "z_post")])
        for end in (pre, post):
            regional.append(end * 1000 + region)
            for axis in range(3):
                position[:, axis] += np.bincount(end, where[axis], len(bodies))
            position[:, 3] += np.bincount(end, minlength=len(bodies))
    keys, regional = np.concatenate(keys), np.concatenate(regional)
    return add_up(keys, np.ones(len(keys))), add_up(regional, np.ones(len(regional))), position, names


def main():
    CACHE.mkdir(exist_ok=True)
    start = time.time()
    weights = pa.ipc.open_file(pa.memory_map(str(
        CACHE.parent / "connectome-weights-male-cns-v1.0-minconf-0.5-traced-only.feather")))
    bodies = np.empty(0, np.int64)
    for k in range(weights.num_record_batches):
        b = weights.get_batch(k)
        bodies = np.union1d(bodies, np.union1d(b.column("body_pre").to_numpy(),
                                               b.column("body_post").to_numpy()))
    batches = reader().num_record_batches
    print(f"{len(bodies):,} neurons, {batches} batches of synapses", flush=True)

    pairs, regions, position = [], [], np.zeros((len(bodies), 4))
    with ThreadPoolExecutor(THREADS) as pool:
        futures = [pool.submit(summarise, range(k, min(k + GROUP, batches)), bodies)
                   for k in range(0, batches, GROUP)]
        for done, future in enumerate(as_completed(futures), 1):
            pair, regional, where, names = future.result()
            pairs.append(pair)
            regions.append(regional)
            position += where
            print(f"{done}/{len(futures)} parts ({(time.time() - start) / 60:.1f} min)", flush=True)

    key, count = add_up(*(np.concatenate(part) for part in zip(*pairs)))
    pd.DataFrame({"pre": bodies[key // len(bodies)], "post": bodies[key % len(bodies)],
                  "weight": count.astype(np.int32)}).to_feather(CACHE / "male_pairs.feather")
    print(f"{len(key):,} pairs, {count.sum():,} synapses in the brain")

    key, count = add_up(*(np.concatenate(part) for part in zip(*regions)))
    best = pd.DataFrame({"body": key // 1000, "region": key % 1000, "count": count})
    best = best.sort_values("count", kind="stable").drop_duplicates("body", keep="last")
    neurons = pd.DataFrame(position[:, :3] / np.maximum(position[:, 3:], 1) * VOXEL_UM,
                           columns=["x_um", "y_um", "z_um"])
    neurons.insert(0, "body", bodies)
    neurons["synapse_ends"] = position[:, 3].astype(np.int64)
    neurons["region"] = pd.Series(np.array(names)[best.region], index=best.body).reindex(neurons.index).to_numpy()
    neurons = neurons[neurons.synapse_ends > 0].reset_index(drop=True)
    neurons.to_feather(CACHE / "male_neurons.feather")
    print(f"{len(neurons):,} neurons with synapses in the brain ({(time.time() - start) / 60:.1f} min)")


if __name__ == "__main__":
    sys.exit(main())
