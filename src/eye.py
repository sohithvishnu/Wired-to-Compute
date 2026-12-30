"""D2: the eye. Maps a screen (elevation x azimuth) onto visual neurons.

Assumptions, to be varied in the sensitivity checks:
* Mi1 (one per column) gives the column grid of each eye.
* Medulla dorsal is up. Medulla *posterior* looks to the *front*, because the
  optic chiasm between lamina and medulla reverses the front-back axis.
* Each eye's field is spread linearly over AZIMUTH and ELEVATION. This is a
  flat approximation of a curved sheet, not measured optics.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from networks import Network

VOXEL_NM = np.array([4.0, 4.0, 40.0])
AZIMUTH = (-15.0, 150.0)    # degrees for the right eye, front to back
ELEVATION = (-60.0, 75.0)   # degrees, bottom to top
ACCEPTANCE = 5.0            # degrees, Gaussian sigma of one column (the blur of the eye)


def _flat_coordinates(position: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(backwards, upwards) coordinates within the best-fit plane of a sheet."""
    centred = position - position.mean(axis=0)
    plane = np.linalg.svd(centred, full_matrices=False)[2][:2]
    up = plane.T @ (plane @ np.array([0.0, -1.0, 0.0]))    # y grows downwards
    up /= np.linalg.norm(up)
    back = plane.T @ (plane @ np.array([0.0, 0.0, 1.0]))   # z grows backwards
    back -= up * (back @ up)
    back /= np.linalg.norm(back)
    return centred @ back, centred @ up


def _spread(v: np.ndarray, low: float, high: float) -> np.ndarray:
    return low + (v - v.min()) / (v.max() - v.min()) * (high - low)


def column_directions(net: Network, types: tuple[str, ...]):
    """Viewing direction of every neuron of `types`.

    A neuron takes the direction of the Mi1 it shares most synapses with, or
    of the nearest Mi1 in space if it touches none.
    """
    nodes = net.nodes
    position = nodes[["pos_x", "pos_y", "pos_z"]].to_numpy() * VOXEL_NM
    w = net.matrix(signed=False)
    links = (w + w.T).tocsr()
    index, azimuth, elevation = [], [], []
    for side, mirror in (("right", 1.0), ("left", -1.0)):
        on_side = (nodes.side == side).to_numpy()
        is_column = on_side & (nodes.cell_type == "Mi1")
        if "column_back" in nodes:  # the male brain comes with a column grid
            mi1 = np.flatnonzero(is_column & nodes.column_back.notna())
            back, up = nodes.column_back.to_numpy()[mi1], nodes.column_up.to_numpy()[mi1]
        else:
            mi1 = np.flatnonzero(is_column)
            back, up = _flat_coordinates(position[mi1])
        # Posterior medulla (largest `back`) maps to the front of the field.
        az = mirror * _spread(-back, *AZIMUTH)
        el = _spread(up, *ELEVATION)

        cells = np.flatnonzero(on_side & nodes.cell_type.isin(types))
        shared = links[cells][:, mi1].toarray()
        column = shared.argmax(axis=1)
        for k in np.flatnonzero(shared.max(axis=1) == 0):
            column[k] = np.linalg.norm(position[mi1] - position[cells[k]], axis=1).argmin()
        own = np.searchsorted(mi1, cells).clip(max=len(mi1) - 1)
        is_mi1 = mi1[own] == cells
        column[is_mi1] = own[is_mi1]

        index.append(cells)
        azimuth.append(az[column])
        elevation.append(el[column])
    return tuple(map(np.concatenate, (index, azimuth, elevation)))


class Eye:
    """Input drive u = B @ screen, one entry per neuron of the network.

    Light hyperpolarises L1-L3 (as photoreceptors do to them), so their drive
    is negative for a bright pixel.
    """

    def __init__(self, net: Network, types=("L1", "L2", "L3"), sign=-1.0,
                 resolution: float = 5.0, acceptance: float = ACCEPTANCE):
        self.azimuth = np.arange(-180 + resolution / 2, 180, resolution)
        self.elevation = np.arange(-60 + resolution / 2, 75, resolution)
        self.shape = (len(self.elevation), len(self.azimuth))
        self.index, self.az, self.el = column_directions(net, types)

        d_az = (self.azimuth[None, :] - self.az[:, None] + 180) % 360 - 180
        g_az = np.exp(-0.5 * (d_az / acceptance) ** 2)
        g_el = np.exp(-0.5 * ((self.elevation[None, :] - self.el[:, None]) / acceptance) ** 2)
        kernel = (g_el[:, :, None] * g_az[:, None, :]).reshape(len(self.index), -1)
        kernel /= kernel.sum(axis=1, keepdims=True)
        kernel[kernel < 1e-4] = 0
        k = sparse.coo_matrix(sign * kernel)
        self.B = sparse.csr_matrix(
            (k.data, (self.index[k.row], k.col)),
            shape=(net.n, kernel.shape[1]), dtype=np.float32)

    def dot(self, azimuth: float, elevation: float = 0.0, radius: float = 10.0):
        az, el = np.meshgrid(self.azimuth, self.elevation)
        d_az = (az - azimuth + 180) % 360 - 180
        return (d_az**2 + (el - elevation) ** 2 <= radius**2).astype(np.float32)

    def __call__(self, screen: np.ndarray) -> np.ndarray:
        return self.B @ screen.ravel()
