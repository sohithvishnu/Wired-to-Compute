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

## Decision: setting rho (departs from the proposal; used in WP2)

The input-normalised matrix has spectral radius exactly 1 because of small
closed loops (R7/R8, L1/L5 groups), so scaling by it leaves most of the network
quiet (descending activity of order 1e-5 at rho = 0.95). Instead:

* sweep rho from about 1 to 6;
* pick the best rho for each network on validation episodes, then score on
  separate test episodes;
* add a little noise to the readout inputs;
* treat the real network and every null model the same way.
