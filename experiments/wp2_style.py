"""One look for every WP2 figure.

Colour carries identity for at most three families at once: the team's colours
for the real network, N1 and N3 (experiments/visuals.py). Those three pass a
colour-blindness check on every pair; a fourth hue did not. N4 keeps the real
wiring and only shuffles the signs, so it takes the real colour, dashed. Null
networks shown as a crowd, and any other family, are grey and named by a label
or legend. N3's green is light on white, so it is always labelled as well.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REAL, N1, N3 = "#2a78d6", "#eb6834", "#1baf7a"
VIOLET, OCHRE, PINK = "#4a3aa7", "#c98500", "#d55181"  # never a network: kinds of damage, neurons, brains
INK, SECONDARY = "#191919", "#666666"   # text
CONTEXT = "#a3a3a0"                     # null-network dots, other families
GRID, AXIS = "#e7e7e7", "#c2c2c2"
DASH = (0, (4, 2))                      # N4: the real wiring, signs shuffled
REFERENCE = (0, (6, 4))                 # reference lines (eye only, noise floor)

LINES = {  # family -> (colour, line style)
    "real": (REAL, "-"), "N1": (N1, "-"), "N3": (N3, "-"), "N4": (REAL, DASH),
    "N0": (CONTEXT, "-"), "N2": (CONTEXT, (0, (1, 1.5))),
}
NAMES = {"real": "real", "N0": "N0 random links", "N1": "N1 same degrees",
         "N2": "N2 same degrees, own signs", "N3": "N3 same region pairs",
         "N4": "N4 real wiring, signs shuffled"}


def apply():
    plt.rcParams.update({
        "font.size": 8.5, "text.color": INK, "axes.labelcolor": SECONDARY,
        "axes.titlesize": 9, "axes.titlecolor": INK, "axes.titlelocation": "left",
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "xtick.color": SECONDARY, "ytick.color": SECONDARY,
        "xtick.labelcolor": SECONDARY, "ytick.labelcolor": SECONDARY,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True,
        "legend.frameon": False, "legend.fontsize": 8,
        "lines.linewidth": 1.6, "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round", "lines.dash_capstyle": "round",
        "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
    })


def line(ax, x, y, family, label=True, **kw):
    """One family's curve in its colour and style, with markers ringed in white."""
    colour, dash = LINES[family]
    return ax.plot(x, y, color=colour, linestyle=dash, marker="o", markersize=3.6,
                   markeredgecolor="white", markeredgewidth=0.6,
                   label=NAMES[family] if label else None, **kw)
