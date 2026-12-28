"""Build figures/explainer.html, a plain-language page about the whole project.

    .venv/bin/python experiments/explainer.py

The charts read results/ and the recorded games in figures/pong_test.html
(`visuals.py pong_html`). The text in explainer_template.html quotes the same
results by hand: check it when they change.
"""

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EPISODE = {"visible": 35, "hidden": 17}  # close to every player's average


def table(name):
    return pd.read_csv(ROOT / "results" / name)


def build():
    tasks, summary = table("wp2_tasks.csv"), table("wp2_summary.csv")
    perf = {}
    for task, block in tasks.groupby("task"):
        base = summary[summary.task == task].iloc[0]
        perf[task] = {"eye": base.eye_only, "ideal": base.ideal, "none": base.no_control}
        for readout in ("descending", "all"):
            s = block[block.readout == readout].groupby("family").test_score.agg(["mean", "min", "max"])
            perf[task][readout] = {f: s.loc[f].round(4).tolist() for f in s.index}

    cuts = table("wp2_shortcuts.csv").groupby("share")[["steps_to_outputs", "error_absolute"]].mean()
    cuts = cuts.loc[[0, 0.001, 0.01, 0.03, 0.1, 1.0]].reset_index().round(4).to_numpy().tolist()

    lesions, extra = table("wp3_lesions.csv"), table("wp3_extra.csv")
    real = lesions[lesions.family == "real"]
    one = real[real["size"].isin([0, 0.01])].groupby("strategy")[["acute", "retrained"]].mean()
    chance = extra[extra.lesion == "random 1%"].error
    hurt = [["No damage", *one.loc["intact"], None, None],
            ["Random 1%", chance.mean(), one.loc["random", "retrained"], chance.min(), chance.max()],
            ["1% most connected", *one.loc["degree"], None, None],
            ["1% on most shortest paths", *one.loc["betweenness"], None, None]]

    g = table("wp4_spiking_groups.csv")
    left = lambda how, size: 1 + g[(g.strategy == how) & (g["size"] == size)].change  # noqa: E731
    feed = [["Top 0.1% by flow", left("flow", 0.001).item(), None, None, "real"]]
    feed += [[f"Top {100 * s:g}% by connections", left("degree", s).item(), None, None, ""] for s in (0.001, 0.01, 0.03)]
    r = left("random", 0.01)
    feed.append(["Random 1%", r.mean(), r.min(), r.max(), "ref"])

    page = (ROOT / "figures" / "pong_test.html").read_text()
    replay = json.JSONDecoder().raw_decode(page[page.index('{"court"'):])[0]
    games = {}
    for level, block in replay["levels"].items():
        k = EPISODE[level]
        games[level] = {n: {c: [row[k] for row in x[c]] for c in ("bx", "by", "px")}
                        | {"avg": sum(block["scores"][n]) / len(block["scores"][n])}
                        for n, x in block["games"].items()}
    data = {"perf": perf, "cuts": cuts, "hurt": hurt, "feed": feed, "pong": games,
            "hidden": replay["court"]["hidden"], "paddle": replay["court"]["paddle"]}
    template = (ROOT / "experiments" / "explainer_template.html").read_text()
    text = json.dumps(data, allow_nan=False)
    (ROOT / "figures" / "explainer.html").write_text(template.replace("/*DATA*/", text))
    print(json.dumps({k: data[k] for k in ("perf", "cuts", "hurt", "feed")}, indent=None))


if __name__ == "__main__":
    build()
