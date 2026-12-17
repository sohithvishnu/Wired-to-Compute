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

## Chloe

## Sohith
