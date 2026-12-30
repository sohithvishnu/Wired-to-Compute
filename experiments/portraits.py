"""Portraits of the neurons that steer, drawn with their real shapes.

    .venv/bin/python data/neuron_shapes.py        (once, needs the internet)
    .venv/bin/python experiments/portraits.py [circuit] [route] [cord] [breakup]

circuit  the 0.1% of inner neurons whose loss changes the turn command most, with
         the outputs that matter most, in the female and in the male brain
route    the strongest route from the eye to DNge141 (the output that matters most
         in the female) through four cell types that connect in the same order in
         both brains
cord     the male circuit seen from above, with the nerve cord it talks to
breakup  which neurons still hang together as the best connected ones are removed,
         in the real wiring and in N1 (the numbers are those of wp3_percolation.py)

Every bright line is a real neuron at its real place; the faint dots are the
other neurons of the visual-to-motor part, the faint shell is the brain's
surface. Colour tells what a neuron does: it brings news from the eye (violet),
sits in the central brain or comes up from the body (amber), or carries the command out of the brain (pink).
The effect of a neuron comes from experiments/wp3_damage.py.

Outputs: figures/large/portrait_*.png (full size, about 70 MB, not in git) and
light copies figures/portrait_*.jpg; on a dark ground for the talk, and with
_print in the name on white for the report.
"""

from __future__ import annotations

import pickle
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.ndimage import gaussian_filter, minimum_filter, zoom
from scipy.sparse.csgraph import connected_components, dijkstra

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "data"), str(ROOT / "src")]

import neuron_shapes  # noqa: E402
import wp2_style as style  # noqa: E402
from neuron_shapes import CELL_NM, OUTPUTS, outline, shapes  # noqa: E402
from nullmodels import sample  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (after wp2_style picks the backend)

FIG = ROOT / "figures"
VOXEL_UM = np.array([0.004, 0.004, 0.04])  # of the neuron positions, in both networks
BRAIN_ENDS = 342  # um; behind this plane lie the neck and the nerve cord of the male
MALE_WIDTH = 45 + 727
MIRROR = 189 + 855  # um; the FlyWire volume is a mirror image of the fly, so its x runs backwards
ROUTE = ("L3", "Mi9", "MeLp1", "DNge141")
SIDES = ("right", "right", "right", "left")  # the eye on one side, the output on the other

# role: colour on dark, colour on white, name
ROLES = {"eye": ("#8f7dff", style.VIOLET, "from the eye to the brain"),
         "central": ("#ffb020", style.OCHRE, "central brain, or up from the body"),
         "output": ("#ff6b9d", style.PINK, "outputs to the body")}
STEPS = (("#eaf2ff", "#7d8894"), ("#38c7a2", style.N3), ROLES["eye"][:2], ROLES["output"][:2])


def place(brain, um):
    """Micrometres as seen from the front: the fly's right is on the left of the picture."""
    um = np.array(um, float)
    if brain == "female":
        um[:, 0] = MIRROR - um[:, 0]
    return um


def results_of(brain):
    return ROOT / "results" / ("male" if brain == "male" else "")


def rgb(colour):
    return np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)]) / 255


@lru_cache(maxsize=2)
def network(brain):
    path = ROOT / "data" / "cache" / f"{'male_' if brain == 'male' else ''}visual_to_motor_5.pkl"
    return pickle.loads(path.read_bytes())


@lru_cache(maxsize=2)
def importance(brain):
    return pd.read_csv(results_of(brain) / "wp3_neurons.csv.gz")


def cell_types(net):
    return net.nodes.cell_type.fillna(net.nodes.hemibrain_type).fillna("").to_numpy()


class Picture:
    """A picture built up in layers: glass shell, dust of all neurons, then the chosen neurons on top."""

    FINE = 2  # neurons are drawn at twice the size and averaged down, which smooths their edges

    def __init__(self, low, high, per_um, dark):
        self.low, self.per_um, self.dark = np.asarray(low, float), per_um, dark
        self.shape = tuple(np.ceil((np.asarray(high, float) - low) * per_um).astype(int)[::-1])
        self.ground = rgb("#06080c") if dark else np.ones(3)
        self.rgb = np.ones((*self.shape, 3)) * self.ground

    def collect(self, xy, weight=None, scale=1.0):
        h, w = (int(np.ceil(s * scale)) for s in self.shape)
        at = np.floor((xy - self.low) * self.per_um * scale).astype(int)
        inside = (at[:, 0] >= 0) & (at[:, 0] < w) & (at[:, 1] >= 0) & (at[:, 1] < h)
        weight = None if weight is None else weight[inside]
        return np.bincount(at[inside, 1] * w + at[inside, 0], weight, h * w).reshape(h, w).astype(float)

    def add(self, light, colour, strength=1.0):
        """Lay one colour over the picture; `light` runs from 0 (nothing) to 1 (full colour)."""
        cover = np.clip(light * strength, 0, 1)[:, :, None]
        self.rgb = 1 - (1 - self.rgb) * (1 - cover * rgb(colour)) if self.dark else self.rgb * (1 - cover * (1 - rgb(colour)))

    def shell(self, corners_um, faces, view, strength):
        """A glass brain: the surface shows where it turns away from the viewer."""
        rng = np.random.default_rng(0)
        a, b, c = (corners_um[faces[:, k]] for k in range(3))
        normal = np.cross(b - a, c - a)
        area = np.linalg.norm(normal, axis=1)
        steep = 1 - np.abs(normal[:, view[2]]) / np.maximum(area, 1e-12)
        pick = rng.choice(len(faces), 6_000_000, p=area / area.sum())
        u, v = rng.random((2, len(pick), 1))
        flip = u + v > 1
        u, v = np.where(flip, 1 - u, u), np.where(flip, 1 - v, v)
        points = a[pick] + u * (b - a)[pick] + v * (c - a)[pick]
        light = gaussian_filter(self.collect(points[:, view[:2]], (0.06 + steep ** 3)[pick], 0.25), 1.4)
        light = light / np.quantile(light[light > 0], 0.985)
        big = zoom(light, (self.shape[0] / light.shape[0], self.shape[1] / light.shape[1]), order=1)
        self.add(np.clip(big, 0, 1.2), "#5f7f9f" if self.dark else "#9fb0c0", strength)

    def dust(self, xy, strength):
        light = gaussian_filter(self.collect(xy), 0.8 * self.per_um / 4.5)
        self.add(1 - np.exp(-9 * light), "#8fa9c4" if self.dark else "#8496a8", strength)

    def neurons(self, layers, view, thin=0.27, fade=0.62):
        """All chosen neurons as solid threads: the nearer one hides the one behind and darkens it.

        `layers` holds (places in um, radii in um, colour). `thin` is the half width
        of the finest branches in um, `fade` how much the farthest ones lose.
        """
        size, h, w = self.per_um * self.FINE, self.shape[0] * self.FINE, self.shape[1] * self.FINE
        depths = np.concatenate([um[:, view[2]] for um, _, _ in layers])
        first, last = np.quantile(depths, [0.002, 0.998])
        front = np.full(h * w, 2 ** 31 - 1, np.int32)  # depth and layer of the nearest thread, in one number
        for k, (um, radius, _) in enumerate(layers):
            at = np.floor((um[:, view[:2]] - self.low) * size).astype(np.int64)
            level = np.clip((um[:, view[2]] - first) / (last - first), 0, 1)
            code = ((level * 65535).astype(np.int32) << 3) + k
            half = np.maximum(radius, thin) * size
            classes = np.ceil(np.log2(half) * 2)
            for step in np.unique(classes):  # branches of about the same thickness together
                part, reach = classes == step, 2 ** (step / 2)
                x, y, near = at[part, 0], at[part, 1], code[part]
                r = int(np.ceil(reach))
                for dy, dx in np.argwhere(np.hypot(*np.mgrid[-r:r + 1, -r:r + 1]) <= reach + 0.3) - r:
                    ok = (x + dx >= 0) & (x + dx < w) & (y + dy >= 0) & (y + dy < h)
                    np.minimum.at(front, (y[ok] + dy) * w + x[ok] + dx, near[ok])
        front = front.reshape(h, w)
        which = np.where(front < 2 ** 31 - 1, front & 7, -1)
        there = which >= 0
        level = np.where(there, (front >> 3) / 65535, 1.0).astype(np.float32)
        around = gaussian_filter(minimum_filter(level, 2 * int(1.1 * size) + 1), 0.6 * size)
        shade = np.exp(-3.2 * np.clip(level - around - 0.02, 0, None)) * (1 - fade * level)
        colours = np.array([rgb(c) for _, _, c in layers])
        if self.dark:
            fine = colours[which] * shade[:, :, None]
        else:  # on paper, far threads turn pale and hidden ones stay darker
            fine = 1 - (1 - colours[which]) * (0.35 + 0.65 * shade)[:, :, None]
        block = lambda a: a.reshape(self.shape[0], self.FINE, self.shape[1], self.FINE, -1).mean(axis=(1, 3))  # noqa: E731
        cover = block(there.astype(float))
        threads = block(np.where(there[:, :, None], fine, 0))
        if self.dark:
            soft = gaussian_filter(threads, (2.2 * self.per_um, 2.2 * self.per_um, 0))
            self.rgb = 1 - (1 - self.rgb) * (1 - 0.42 * soft)
        self.rgb = self.rgb * (1 - cover) + threads

    def show(self, ax):
        ax.imshow(np.clip(self.rgb, 0, 1), interpolation="lanczos")
        ax.set_axis_off()

    def ruler(self, ax, um, x=0.03, y=0.05, size=9):
        h, w = self.shape
        colour = "#c9d3de" if self.dark else style.SECONDARY
        left, line = x * w, (1 - y) * h
        ax.plot([left, left + um * self.per_um], [line, line], color=colour, lw=1.6, solid_capstyle="butt")
        ax.text(left + um * self.per_um / 2, line - 0.012 * h, f"{um} µm", color=colour, fontsize=size, ha="center", va="bottom")


def group(brain):
    """The circuit's neurons by role: root ids of the most important inner neurons and outputs."""
    table = importance(brain)
    inner = table[table.role == "inner"]
    top = inner.nlargest(round(0.001 * len(inner)), "effect")
    out = table[table.role == "output"].nlargest(OUTPUTS, "effect")
    from_eye = top.super_class.isin(["optic", "visual_projection"])
    return {"eye": top.root_id[from_eye], "central": top.root_id[~from_eye], "output": out.root_id}, top, inner


def crowd(brain):
    return place(brain, network(brain).nodes[["pos_x", "pos_y", "pos_z"]].dropna().to_numpy() * VOXEL_UM)


def surface(name):
    corners, faces = outline(name)
    return place(name, corners / 1000), faces


def frame(brain, view, margin=18):
    corners = surface(brain)[0]
    return corners[:, view[:2]].min(0) - margin, corners[:, view[:2]].max(0) + margin


def stack(brain, stored, ids, colour, brain_only=False):
    """Places (um) and radii (um) of all points of the given neurons, with their colour."""
    cells = np.concatenate([stored[int(i)] for i in ids if int(i) in stored])
    um, radius = place(brain, (cells[:, :3] + 0.5) * CELL_NM / 1000), cells[:, 3] * 0.02
    keep = um[:, 2] < BRAIN_ENDS if brain_only and brain == "male" else slice(None)
    return um[keep], radius[keep], colour


def paint(brain, view, dark, per_um, layers, low, high, **look):
    picture = Picture(low, high, per_um, dark)
    picture.shell(*surface(brain), view, 0.55 if dark else 0.8)
    picture.dust(crowd(brain)[:, view[:2]], 0.22 if dark else 0.30)
    picture.neurons(layers, view, **look)
    return picture


def mark(ax, entries, dark, x, y, size=10, gap=0.052, dot=46):
    for k, (colour, text) in enumerate(entries):
        ax.scatter([x], [y - k * gap], s=dot, color=colour, transform=ax.transAxes, clip_on=False, zorder=5, linewidths=0)
        ax.text(x + 0.013, y - k * gap, text, transform=ax.transAxes, color="#e6ebf1" if dark else style.INK,
                fontsize=size, va="center")


def circuit(dark):
    """Both brains from the front."""
    view = (0, 1, 2)
    for brain in ("female", "male"):
        stored = shapes(brain)
        roles, top, inner = group(brain)
        layers = [stack(brain, stored, roles[r], ROLES[r][0 if dark else 1], brain_only=True) for r in ("eye", "central", "output")]
        low, high = frame(brain, view)
        picture = paint(brain, view, dark, 4.5, layers, low, high)
        h, w = picture.shape
        fig = plt.figure(figsize=(12, 12 * h / w), facecolor="#06080c" if dark else "white")
        ax = fig.add_axes([0, 0, 1, 1])
        picture.show(ax)
        picture.ruler(ax, 100)
        share = (top.effect ** 2).sum() / (inner.effect ** 2).sum()
        mark(ax, [(ROLES[r][0 if dark else 1], f"{ROLES[r][2]} ({len(ids)})") for r, ids in roles.items()], dark, 0.035, 0.93)
        print(f"{brain}: {len(top)} of {len(inner):,} inner neurons carry {share:.0%} of the steering, "
              f"drawn {sum(int(i) in stored for ids in roles.values() for i in ids)} shapes")
        save(fig, f"portrait_{brain}", dark)


def strongest_route(brain, types=ROUTE, sides=SIDES):
    """The route through the given cell types with the largest product of input shares."""
    net = network(brain)
    e, label, side = net.edges, cell_types(net), net.nodes.side.to_numpy()
    share = e.weight.to_numpy() / np.bincount(e.post, weights=e.weight, minlength=net.n)[e.post.to_numpy()]
    level = np.full(net.n, -1)
    for k, (t, s) in enumerate(zip(types, sides)):
        level[(label == t) & (side == s)] = k
    pre, post = e.pre.to_numpy(), e.post.to_numpy()
    ok = (level[pre] >= 0) & (level[post] == level[pre] + 1)
    cost = sparse.csr_matrix((-np.log(share[ok]) + 1e-9, (pre[ok], post[ok])), (net.n, net.n))
    far, back, _ = dijkstra(cost, indices=np.flatnonzero(level == 0), return_predecessors=True, min_only=True)
    ends = np.flatnonzero(level == len(types) - 1)
    path = [ends[np.argmin(far[ends])]]
    while back[path[-1]] >= 0:
        path.append(back[path[-1]])
    path = path[::-1]
    weights = sparse.csr_matrix((e.weight.to_numpy(), (pre, post)), (net.n, net.n))
    return pd.DataFrame({"step": range(len(path)), "type": label[path], "side": side[path],
                         "root_id": net.nodes.root_id.to_numpy()[path],
                         "synapses_to_next": [int(weights[a, b]) for a, b in zip(path, path[1:])] + [0]})


def route(dark):
    """The strongest route to DNge141 through the types of ROUTE, one neuron per step, in both brains."""
    view, colours = (0, 1, 2), [c[0 if dark else 1] for c in STEPS]
    fig = plt.figure(figsize=(12, 3.9), facecolor="#06080c" if dark else "white")
    ink = "#e6ebf1" if dark else style.INK
    for k, brain in enumerate(("female", "male")):
        path = results_of(brain) / "portrait_route.csv"
        table = strongest_route(brain)
        table.to_csv(path, index=False)
        stored = shapes(brain)
        if not all(int(i) in stored for i in table.root_id):
            neuron_shapes.main()
            stored = shapes(brain)
        layers = [stack(brain, stored, [i], c, brain_only=True) for i, c in zip(table.root_id, colours)]
        layers[0] = (layers[0][0], np.full(len(layers[0][1]), 0.9), colours[0])  # one small cell each: drawn thicker
        layers[1] = (layers[1][0], np.full(len(layers[1][1]), 0.9), colours[1])
        low, high = frame(brain, view)
        picture = paint(brain, view, dark, 4.5, layers, low, high, thin=0.45, fade=0.35)
        ax = fig.add_axes([0.005 + 0.5 * k, 0.12, 0.49, 0.8])
        picture.show(ax)
        picture.ruler(ax, 100, size=7.5)
        fig.text(0.25 + 0.5 * k, 0.945, f"{brain} brain", color=ink, fontsize=11, ha="center", va="center")
        steps = list(zip(table.type, table.synapses_to_next))
        x = 0.075 + 0.5 * k
        for (name, count), colour, wide in zip(steps, colours, (0.075, 0.075, 0.09, 0)):
            fig.text(x, 0.055, "●", color=colour, fontsize=12, va="center", ha="right")
            drawn = fig.text(x + 0.004, 0.055, name, color=ink, fontsize=10, va="center")
            if count:
                edge = x + 0.004 + drawn.get_window_extent().width / fig.bbox.width
                fig.text(edge + 0.034, 0.075, f"{count}", color=ink, fontsize=8, va="center", ha="center")
                fig.text(edge + 0.034, 0.045, "⟶", color=ink, fontsize=11, va="center", ha="center")
                x = edge + 0.075
        print(brain, " > ".join(table.type), "synapses", list(table.synapses_to_next[:-1]))
    save(fig, "portrait_route", dark)


def cord(dark):
    """The male circuit from above: the outputs run through the neck into the nerve cord."""
    view, brain = (0, 2, 1), "male"
    turned = lambda um: um * [-1, 1, 1] + [MALE_WIDTH, 0, 0]  # noqa: E731  (from above, the fly's right is on the right)
    stored = shapes(brain)
    roles, _, _ = group(brain)
    layers = []
    for r in ("eye", "central", "output"):
        um, radius, colour = stack(brain, stored, roles[r], ROLES[r][0 if dark else 1])
        layers.append((turned(um), radius, colour))
    shells = [(turned(corners), faces) for corners, faces in (surface("male"), surface("male_cord"))]
    corners = np.concatenate([c for c, _ in shells])[:, view[:2]]
    picture = Picture(corners.min(0) - 18, corners.max(0) + 18, 4.0, dark)
    for shell in shells:
        picture.shell(*shell, view, 0.55 if dark else 0.8)
    picture.dust(turned(crowd(brain))[:, view[:2]], 0.22 if dark else 0.30)
    picture.neurons(layers, view, fade=0.38)
    h, w = picture.shape
    fig = plt.figure(figsize=(8.5, 8.5 * h / w), facecolor="#06080c" if dark else "white")
    ax = fig.add_axes([0, 0, 1, 1])
    picture.show(ax)
    picture.ruler(ax, 100, y=0.03)
    mark(ax, [(ROLES[r][0 if dark else 1], f"{ROLES[r][2]} ({len(ids)})") for r, ids in roles.items()], dark, 0.035, 0.40, gap=0.03)
    for text, x, y in (("brain", 0.985, 0.955), ("neck", 0.555, 0.63), ("nerve cord", 0.70, 0.47)):
        ax.text(x, y, text, transform=ax.transAxes, ha="right" if text == "brain" else "left", fontsize=10,
                color="#c9d3de" if dark else style.SECONDARY)
    save(fig, "portrait_cord", dark)


def breakup(dark):
    """The network falling apart as its best connected neurons go, in the real wiring and in N1."""
    brain, view, shares = "female", (0, 1, 2), (0.0, 0.1, 0.2, 0.3, 0.4)
    net = network(brain)
    known = np.isfinite(net.nodes.pos_x.to_numpy())
    xy = place(brain, net.nodes[["pos_x", "pos_y", "pos_z"]].to_numpy() * VOXEL_UM)[:, :2]
    ends = np.isin(cell_types(net), ("L1", "L2", "L3")) | (net.nodes.super_class == "descending").to_numpy()
    low, high = frame(brain, view, margin=6)
    ink, pale = ("#e6ebf1", "#4d5967") if dark else (style.INK, "#c3cad2")
    rows = (("real", "real wiring", "#4aa3ff" if dark else style.REAL), ("N1", "random partners\n(N1)", "#ff8a4c" if dark else style.N1))
    fig = plt.figure(figsize=(12, 3.0), facecolor="#06080c" if dark else "white")
    for r, (family, name, colour) in enumerate(rows):
        wiring = (net if family == "real" else sample(net, family, 0)).matrix(signed=False)
        degree = net.edges.pre.value_counts().reindex(range(net.n), fill_value=0).to_numpy() + np.bincount(net.edges.post, minlength=net.n)
        inner = np.random.default_rng(0).permutation(np.flatnonzero(~ends))
        order = inner[np.argsort(-degree[inner], kind="stable")]
        fig.text(0.075, 0.68 - 0.44 * r, name, color=ink, fontsize=10, ha="right", va="center")
        for k, share in enumerate(shares):
            stay = np.ones(net.n, bool)
            stay[order[:round(share * len(order))]] = False
            only = sparse.diags(stay.astype(np.float32))
            label = connected_components(only @ wiring @ only, directed=True, connection="strong")[1]
            together = stay & (label == np.bincount(label[stay]).argmax())
            picture = Picture(low, high, 1.9, dark)
            picture.shell(*surface(brain), view, 0.30 if dark else 0.45)
            for group_of, shade, strength in ((stay & ~together, pale, 0.55), (together, colour, 0.95)):
                light = gaussian_filter(picture.collect(xy[group_of & known]), 0.75)
                picture.add(1 - np.exp(-5 * light), shade, strength)
            ax = fig.add_axes([0.085 + 0.183 * k, 0.47 - 0.44 * r, 0.178, 0.42])
            picture.show(ax)
            ax.text(0.5, -0.02, f"{together.mean():.0%} still connected", transform=ax.transAxes, color=ink, fontsize=8.5,
                    ha="center", va="center")
            if r == 0:
                fig.text(0.085 + 0.183 * k + 0.089, 0.945, "nothing removed" if share == 0 else f"top {share:.0%} of hubs gone",
                         color=ink, fontsize=10, ha="center", va="center")
            print(family, share, f"{together.mean():.3f}")
    save(fig, "portrait_breakup", dark)


def save(fig, name, dark):
    """Full size for slides and print (figures/large, not in git), and a light copy for the repository."""
    name += "" if dark else "_print"
    (FIG / "large").mkdir(exist_ok=True)
    fig.savefig(FIG / "large" / f"{name}.png", dpi=300, facecolor=fig.get_facecolor(), bbox_inches=None)
    fig.savefig(FIG / f"{name}.jpg", dpi=180, facecolor=fig.get_facecolor(), bbox_inches=None, pil_kwargs={"quality": 88})
    plt.close(fig)
    print("wrote", name)


if __name__ == "__main__":
    style.apply()
    todo = sys.argv[1:] or ["circuit", "route", "cord", "breakup"]
    for ground in (True, False):
        for name in todo:
            {"circuit": circuit, "route": route, "cord": cord, "breakup": breakup}[name](ground)
