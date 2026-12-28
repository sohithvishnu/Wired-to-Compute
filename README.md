# Wired to compute?

Is the wiring of the fruit fly's brain special? We compare it with shuffled
copies of itself: in structure, in what it can do, and in how it breaks.

The predictions, written before every round of runs, are in
`notes/wp3_wp4_plan.md`.

## Rebuild WP0

    uv venv --python 3.12 .venv
    uv pip install --python .venv/bin/python -r requirements.txt
    python3 data/download.py
    .venv/bin/python -m pytest -q tests
    .venv/bin/python experiments/wp0.py    # about 35 s

## Choices the proposal did not fix

* A link needs at least 5 synapses per neuron pair, summed over regions.
* Dopamine, serotonin, octopamine and unknown senders have sign 0.
* Photoreceptors are inhibitory (histamine), overriding the predicted label.
* The screen drives L1-L3 (negative for light), not the photoreceptors, many
  of which have no link of 5 or more synapses.
* A neuron's region is the neuropil holding most of its synapses.
* Eye geometry assumptions are listed in `src/eye.py`.

## Rebuild WP2 (function)

    .venv/bin/python experiments/wp2.py run 20 6   # 20 nulls per family, 6 workers
    .venv/bin/python experiments/wp2.py report

`run` is resumable: stop it at any time and start it again; networks already
in `results/wp2_tasks.csv` are skipped. The first call caches the
visual-to-motor network in `data/cache/` (not committed).

Outputs:

* `results/wp2_tasks.csv` (D5): one row per task, network and readout, with
  the chosen rho and penalty, the validation error for every rho, and the
  test score of every test episode (`ep0`, `ep1`, ...).
* `results/wp2_reference.csv`: the ideal and do-nothing controllers.
* `results/wp2_summary.csv`: real network against each null family.

Tasks (`src/tasks/`):

* `bar`: T1 bar fixation. Score: mean |angle| in degrees (lower is better).
* `pong`: T2 Pong with the ball always visible. Score: share of balls
  returned (higher is better).
* `pong_hidden`: the same, but the ball is invisible in the middle of the
  screen and reappears a few steps before it lands (needs memory).

Readouts: `descending` (the 1,256 descending neurons; the main readout),
`all` (every neuron of the subnetwork, at the rho chosen for `descending`;
how much the network *holds* versus what it *delivers* to its outputs, H4),
and `eye` (the eye's drive with no brain).

## Visuals

    .venv/bin/python experiments/visuals.py pong_html

Builds `figures/pong_test.html`: an interactive replay of the real fly
brain, a shuffled brain (N1), the eye alone, and the perfect controller
playing Pong, both with the ball always visible and with it hidden
mid-flight. Open the file directly in a browser. `pong_animation` makes
the static `figures/pong_test.gif` comparison instead; `animation`/`html`
are the equivalent bar-task replays. Needs the FlyWire data
(`data/download.py flywire`) and `results/wp2_tasks.csv`, which holds the rho
chosen for each network.

    .venv/bin/python experiments/explainer.py

Builds `figures/explainer.html`, a plain-language page about the whole
project. Its charts read `results/`; numbers in the text are typed by hand.

## C1 (lesions), first version

`src/lesions.py` removes neurons by strategy (random, hub, bridge, region,
excitatory, inhibitory). Do not use it for experiments: removing neurons
renumbers the outputs, and normalising afterwards hides the damage. The
experiments use `src/damage.py`, which silences neurons in place.

## Decision: setting rho (departs from the proposal; used in WP2)

The input-normalised matrix has spectral radius exactly 1 because of small
closed loops (R7/R8, L1/L5 groups), so scaling by it leaves most of the network
quiet (descending activity of order 1e-5 at rho = 0.95). Instead:

* sweep rho over 0.1, 0.25, 0.5, 1, 2, 3 (a first sweep from 0.5 to 8 put the
  real network's best near 2 and a degree-preserving null's at 0.5, with
  4 and above near chance for both);
* pick the best rho for each network on validation episodes, then score on
  separate test episodes;
* add a little noise to the readout inputs;
* treat the real network and every null model the same way.

## Rebuild WP3 and WP4

Every script explains itself in its first lines. `run` does the work and can
be stopped and started again; `report` prints the results. The two numbers
after `run` are the null networks per family and the worker processes. A
worker needs about 1 GB of memory (2.2 GB for the memory task).

| Script in `experiments/` | Question |
|---|---|
| `wp2_shortcuts.py` | Does steering improve if a few links are rewired at random? |
| `wp2_tradeoff.py` | Do these shortcuts cost memory? |
| `wp3_percolation.py` | How does the network fall apart when neurons or links go? |
| `wp3_theory.py` | Percolation formula, driver neurons, other senses, lost synapses |
| `wp3_damage.py` | Which neurons does steering depend on, and which measure predicts it? |
| `wp3_rescue.py` | Can a second injury repair the first? |
| `wp4_spiking.py` | Do the damage predictors also work in a published spiking model? |
| `wp4_innate.py` | What does the wiring do without any training? |
| `wp4_biology.py` | Escape direction and motion detectors, against known biology |
| `wp4_speeds.py` | The same motion detectors with the measured speeds of their inputs |
| `wp4_ladder.py` | How much of the wiring must be kept before each property comes back? |
| `wp4_learning.py` | How much training does each wiring need? |
| `wp4_settings.py` | In how many of 80 random model settings does each verdict hold? |
| `wp4_twobrains.py` | How alike are the female and the male brain? |
| `wp5_flytasks.py` | Tasks that flies evolved for: chasing, seeing rotation |

Not finished on 28 December 2026: `wp1_male.py`, `wp2_tradeoff.py`,
`wp3_rescue.py`, `wp4_ladder.py`, `wp4_learning.py`, `wp4_settings.py`,
`wp4_speeds.py`, `wp5_flytasks.py` and the steps `errors`, `control` and
`senses` of `wp3_theory.py`. Their code is here; their results will follow.

Figures: `wp34_figures.py`, `followup_figures.py`, `overview_figure.py` and
`film.py` (the film of a signal crossing the brain). They draw from `results/`
and take seconds, the film about a minute.

`wp3_damage.py` has steps that build on each other: `neurons`, then `check`,
`groups`, `extra` and `predict`. `wp3_rescue.py` needs `extra`.

### The null models

| Name | Keeps |
|---|---|
| N0 | number of neurons and links |
| N1 | every neuron's number of incoming and outgoing links |
| N2 | N1, and every sender's weights and signs |
| N3 | N1, and the number of links between every pair of brain regions |
| N4 | every link; only the signs of the neurons are shuffled |
| N5 | N2, and how long the links of every neuron are |
| N6 | N2, and the cell type and side of every link's receiver |
| N7 | N5 and N6 together |

N0-N4 are in `src/nullmodels.py`, N5-N7 use the swaps in `src/spatial.py`.

### The male brain

    python3 data/download.py male                  # 566 MB
    .venv/bin/python data/male_regions.py          # about 1 GB of traffic, 120 MB kept
    .venv/bin/python experiments/wp1_male.py run 5 3
    BRAIN=male .venv/bin/python experiments/wp4_innate.py run 10 3

`BRAIN=male` works for every `wp2` to `wp5` script and writes to
`results/male/`. `THRESHOLD=10` raises the number of synapses a link needs
(default 5) and writes to `results/male/threshold_10/`.
