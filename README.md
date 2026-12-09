# Wired to compute?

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

Readouts: `descending` (the 1,301 descending neurons; the main readout),
`all` (every neuron of the subnetwork, at the rho chosen for `descending`;
how much the network *holds* versus what it *delivers* to its outputs, H4),
and `eye` (the eye's drive with no brain).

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
