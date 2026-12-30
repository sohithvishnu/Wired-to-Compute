# Contribution log (issue E2)

Each of us adds a dated line for every work session. The author contributions
statement at the end of the report is written from this log.

## Shivamm

* **14 Dec.** Set the repository up from scratch and checked that WP0 rebuilds the
  committed numbers. Wrote and ran:
  * the B1 robustness grid (`experiments/wp2_robustness.py`);
  * the distance, signal and delay analysis (`experiments/wp2_mechanism.py`),
    which found that the real outputs are 3.6 steps from the eye against 1.5 in
    N1, and that the bar's position reaches them about 10 steps late;
  * the memory-capacity task (`experiments/wp2_memory.py`);
  * the relative-noise version of the WP2 grid (`experiments/wp2_relative.py`);
  * tests for the new code (`tests/test_wp2_extra.py`).

  Started the B4 memory runs and the extension of WP2 to 20 nulls per family.
  Summary in `notes/wp2_function.md`.
* **15 Dec.** Finished B2/B3 at the first noise level: WP2 now has 20 nulls per
  family on all three tasks, and the real network is worse than N0–N3 at the
  descending neurons in the same order on every task. Found and fixed two
  flaws in my own memory-capacity run (the all-neuron readout inherited the
  descending rho, and its penalty grid was too short), then reran it. Wrote
  the Pong decoding analysis (`experiments/wp2_decoding.py`), which asks what
  the network knows about the ball while it is hidden. Started the
  relative-noise runs (B2, second noise level).
* **16 Dec.** Finished the remaining runs: the WP2 grid at relative noise
  (all 52 networks) and memory capacity at relative noise. Widened the rho
  sweep to 64 for the real network and N4, which were still improving at the
  top of the grid (`wp2_memory.py edge`), so every memory readout now peaks
  inside the sweep. Drew the memory, decoding and relative-noise figures
  (`experiments/wp2_figures.py`). Brought the B5 draft
  (`notes/report_b5_draft.md`) up to date: function results with the final
  numbers, and a related-work section with 21 checked references.
* **24 Dec.** Wrote down twelve predictions for the next round before running it
  (`notes/wp3_wp4_plan.md`), then ran it:
  * shortcuts: rewiring a small share of the real links at random repairs the
    steering (`experiments/wp2_shortcuts.py`);
  * the untrained wiring: mirror symmetry, the steering neuron DNa02 and the
    escape route (`experiments/wp4_innate.py`);
  * damage: importance of every single neuron, group lesions, and which network
    measures predict them (`experiments/wp3_damage.py`, `src/damage.py`);
  * percolation of neurons and links (`experiments/wp3_percolation.py`);
  * tests in `tests/test_wp3_wp4.py`.
* **25 Dec.** Rebuilt the male brain (male CNS v1.0) in the same form as FlyWire
  (`data/male_regions.py`, `src/male.py`) and compared the two brains cell type
  by cell type. Wrote three new null models: same link lengths (N5), same cell
  types and sides (N6), and both (N7) (`src/spatial.py`). Added predictions
  13–39 and the experiments that test them: escape direction and motion
  detectors, the ladder of null models, learning curves, 80 random model
  settings, percolation theory, pairs of lesions, the speed of the detectors'
  input cells, and two fly tasks. Drew the overview figure and the film of a
  signal crossing the brain. Wrote a plain-language guide for the group and
  the README section for WP3 and WP4; tests in `tests/test_round2.py`.
* **28 Dec.** Added predictions 40-48 and the scripts that test them: how few
  neurons are enough to steer (`experiments/wp3_minimal.py`), one readout for
  two brains (`experiments/wp4_transplant.py`), rewiring that creates no
  shortcuts (`experiments/wp2_layers.py`), a null model that keeps every
  neuron's distance from the eye (N8), and fresh games for Pong
  (`experiments/wp2_pong_repeat.py`). Drew the neurons with their real shapes
  (`data/neuron_shapes.py`, `experiments/portraits.py`) and the metro map of the
  shortest routes (`experiments/metro.py`). Set up the LaTeX report in the
  course's template. Checked the spiking-model branch: its tests pass and its
  numbers can be rebuilt. Started a night of runs: more copies, the male brain,
  80 model settings, two checks of our own choices.
* **29 Dec.** Analysed the runs against predictions 1-48: about half came out as
  written, 10 were wrong. Dropped the claim that the real wiring is worse than N3
  at Pong, because it did not hold in fresh games. Found a mistake of my own in
  the memory trade-off (N5 and N6 were measured on the wrong wiring), fixed it,
  added a test and measured them again. Wrote predictions 49-68 for round 6 (what
  is written in the wiring, how short its description can be, what shortcuts
  cost), the scripts for it (`wp4_mirror.py`, `wp4_price.py`, `wp4_plan.py`,
  `wp2_senses.py`) and `tests/test_round6.py`, and ran them.
* **30 Dec.** Read the results of round 6. Eight fresh runs showed that the bar
  error of the real network with fixed noise (56.9 degrees) was a bad draw: the
  mean is 37.5. Corrected it in `notes/wp2_function.md`; the order of the networks
  stays. Wrote `notes/wp3_wp4_findings.md`, every finding in plain words with a
  verdict on each of the 68 predictions. Drew the figures for the runs of 28 and
  29 December (`experiments/round6_figures.py`, `followup_figures.py`,
  `wp34_figures.py`). Wrote predictions 69-72 and the script for the last
  comparison, in which the null models play the same fresh episodes as the real
  network (`wp2_pong_repeat.py fair`).

## Chloe

## Sohith
