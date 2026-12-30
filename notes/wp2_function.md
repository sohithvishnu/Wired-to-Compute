# WP2 (function): what the robustness and mechanism runs show

Shivamm, 14–16 December 2026. Corrected on 30 December: the scores of the
real network now rest on eight fresh runs (see "The real network in fresh
runs"). Issues B1 (robustness), B2/B3 (20 nulls per
family, and a rerun at a second noise level) and part of B4 (decoding,
memory). All numbers are from the scripts
below; rerun them to reproduce.

## The starting point (WP2 Stage A)

On the bar task, a readout from the descending neurons steers far worse on the
real network than on degree-preserving nulls: a mean error of 57° against 12°
for N1 in the first run (37° in fresh runs, see below). A readout from all neurons scores about the same on every network,
around 10–11°. So the information is in the network but does not reach the
outputs as well. Pong shows the same pattern.

## B2/B3: the real network against 20 nulls per family

`experiments/wp2.py run 20 6` extended Stage A from 10 to 20 networks per
null family (15 Dec, 4.8 h, no failures). `results/wp2_summary.csv` holds
every comparison. The tests are Crawford–Howell t-tests, Holm-corrected over
the five families within each task and readout.

Descending readout (the main one), first run:

| Task (score) | real | N0 | N1 | N2 | N3 | N4 | eye only | ideal | no control |
|---|---|---|---|---|---|---|---|---|---|
| Bar (mean error in °, lower is better) | 56.9 | 11.1 | 11.8 | 11.1 | 27.6 | 65.5 | 10.0 | 9.7 | 85.4 |
| Pong (share of balls returned) | 0.27 | 0.47 | 0.46 | 0.47 | 0.34 | 0.21 | 0.48 | 0.96 | 0.21 |
| Pong, ball hidden mid-flight | 0.28 | 0.36 | 0.35 | 0.36 | 0.29 | 0.22 | 0.30 | 0.96 | 0.22 |

All-neuron readout:

| Task | real | N0 | N1 | N2 | N3 | N4 |
|---|---|---|---|---|---|---|
| Bar | 10.6 | 10.2 | 10.6 | 10.4 | 10.9 | 11.4 |
| Pong | 0.44 | 0.49 | 0.48 | 0.48 | 0.46 | 0.39 |
| Pong, hidden | 0.40 | 0.40 | 0.39 | 0.40 | 0.40 | 0.37 |

### The real network in fresh runs (29 December)

In the tables above every network was trained and tested once. Over 20 networks
the luck of one run averages out; for the one real network it does not. So the
real network was trained and tested eight more times on every task and at both
noise levels, with new noise, new training episodes and new test episodes, at the
rho it had chosen (`experiments/wp2_pong_repeat.py`; `results/wp2_repeats.csv`,
`results/wp2_pong_repeat.csv`).

| Task, noise | first run | eight fresh runs: mean (lowest to highest) | N0–N2 | N3 | N4 |
|---|---|---|---|---|---|
| Bar, fixed (°, lower is better) | 56.9 | **37.5** (30.8 to 47.1) | 11.1–11.8 | 27.6 | 65.5 |
| Bar, relative (°) | 22.7 | **23.2** (20.4 to 24.9) | 10.8–10.9 | 16.4 | 25.8 |
| Pong, fixed (share returned) | 0.27 | **0.33** (0.28 to 0.36) | 0.46–0.47 | 0.34* | 0.21* |
| Pong, relative | 0.39 | **0.37** (0.33 to 0.41) | 0.48 | 0.43 | 0.36 |
| Hidden Pong, fixed | 0.28 | **0.23** (0.21 to 0.24) | 0.35–0.36 | 0.29 | 0.22 |
| Hidden Pong, relative | 0.35 | **0.33** (0.29 to 0.38) | 0.37 | 0.34 | 0.32 |

\* fresh as well: every N3 and N4 network played four more times.

* **The first bar score with fixed noise was a bad draw.** 56.9° lies outside the
  range of all eight fresh runs. That run scored 33° on its validation episodes
  and 57° on its test episodes. The same test episodes also cost the N4 networks
  11° compared with validation, N3 only 2° and N0–N2 nothing: they seem hard
  for networks with long routes.
* **The verdicts stay.** The real network is worse than N0–N2 on the bar and at
  Pong, at both noise levels (Holm p ≤ 0.007), and worse than N3 on the bar (Holm
  p ≤ 1e-4). At Pong with fixed noise it is level with N3 (p = 0.86); we first
  wrote that it was worse (0.27 against 0.34), which was another bad draw. With
  relative noise it is a little below N3 (Holm p = 0.03), but there the N3
  networks played other games, so we do not lean on it. At
  hidden Pong with fixed noise it does no better than doing nothing (0.22), and
  with relative noise nothing separates the networks.
* **For sizes, use relative noise.** Those scores hardly move between runs
  (23.2°, standard deviation 1.6°). With fixed noise the size of the gap depends
  on the episodes.
* **Still open.** The settings of B1, the shortcuts and the ladder of null models
  use the first run's episodes. Within each of these tables all networks face the
  same episodes, so their order is fair, but with fixed noise the errors of
  networks with long routes (real, N4, N6, N7, N8) are probably too high. The null
  networks have to play the fresh episodes too. Until then the comparison with N4
  on the bar stays open.

1. **Nearly the same order on all three tasks.** At the descending neurons it
   is N0 ≈ N1 ≈ N2 > N3 > real > N4 on the bar; at Pong the real network is level
   with N3. In the first run it is worse than N0–N2 on every task (Holm
   p ≤ 0.014), and the fresh runs agree for the bar and for Pong. It is better than
   N4 at Pong (p = 1e-6).
2. **The order follows the distance from the eye** (see "Why" below). N0–N2
   put the outputs 1.5 steps from the eye, N3 2.9 and the real network 3.6.
   N4 keeps the real distance but shuffles which neurons inhibit, and it does
   worst.
3. **The real weights and signs alone change nothing.** N2 (N1 plus the real
   weights and signs) scores like N1 on every task. What matters is the
   topology.
4. **Reading all neurons removes the gap.** Every network is within about 1°
   on bar and 0.05 on Pong. The information is in the network; what the real
   wiring lacks is speed to the outputs.
5. **Memory helps only when the ball is hidden.** With the ball hidden for
   part of its flight, reading all neurons beats reading the eye directly
   (0.37–0.40 against 0.30), for real and random wiring alike. With the ball
   visible there is no gain (0.44–0.49 against 0.48). The real wiring is no
   better than random at this.

Caveats for the report:

* With 20 nulls the rank-based p-value cannot go below 2/21 = 0.095 (0.48
  after Holm), so it can never be significant on its own here. The t-test
  carries the inference. The rank test still shows that in most comparisons
  the real network lies outside the range of all 20 nulls.
* The all-neuron readout reuses the rho chosen for the descending readout
  (README). On bar it picks the lowest penalty in its grid (10) for 43 of
  101 networks. Its scores are close to the ideal, so this barely matters
  here, but the report should say it.
* Ends of the rho sweep (0.1–3). The real network chooses inside it (bar 2,
  Pong 2, hidden-ball Pong 1). 12 of the 303 descending readouts chose the
  lowest rho, 0.1: Pong for 5 N0, 2 N1 and 2 N2 networks, and hidden-ball
  Pong for 3 N4 networks. One N4 network (seed 17) chose the highest, 3, on
  Pong. A null at the edge could only score better with a wider sweep, so
  where the real network is worse the gap is, if anything, underestimated.
  Only the comparisons with N4 on the two Pong tasks could move.

## B2 at a second noise level: relative readout noise (done 16 Dec, first run)

`experiments/wp2_relative.py run 10 6` reruns the whole WP2 grid with the
readout noise set to 10% of each neuron's own spread (measured on noise-free
training episodes) instead of a fixed 1e-3. 10 nulls per family; results in
`results/wp2_summary_relative.csv`, figure `figures/wp2_tasks_relative.png`
(the absolute-noise one is `figures/wp2_tasks.png`).

Descending readout, mean and 95% interval (bootstrapped over test episodes
for the real network and over networks for the nulls):

Absolute noise 1e-3, 20 nulls per family:

| Task | real | N0 | N1 | N2 | N3 | N4 | eye only |
|---|---|---|---|---|---|---|---|
| Bar (°, lower is better) | 56.9 [54.4, 59.5] | 11.1 [10.9, 11.2] | 11.8 [11.6, 11.9] | 11.1 [11.0, 11.2] | 27.6 [26.9, 28.4] | 65.5 [63.2, 67.8] | 10.0 |
| Pong | 0.27 [0.24, 0.29] | 0.47 [0.46, 0.48] | 0.46 [0.45, 0.47] | 0.47 [0.46, 0.48] | 0.34 [0.33, 0.36] | 0.21 [0.20, 0.22] | 0.48 |
| Pong, ball hidden | 0.28 [0.25, 0.33] | 0.36 [0.35, 0.36] | 0.35 [0.34, 0.36] | 0.36 [0.35, 0.37] | 0.29 [0.28, 0.30] | 0.22 [0.21, 0.23] | 0.30 |

Relative noise, 10 nulls per family:

| Task | real | N0 | N1 | N2 | N3 | N4 | eye only |
|---|---|---|---|---|---|---|---|
| Bar (°, lower is better) | 22.7 [20.8, 24.7] | 10.9 [10.8, 11.1] | 10.8 [10.7, 11.0] | 10.9 [10.8, 11.0] | 16.4 [16.0, 16.7] | 25.8 [24.9, 26.6] | 10.1 |
| Pong | 0.39 [0.35, 0.44] | 0.48 [0.47, 0.49] | 0.48 [0.47, 0.50] | 0.48 [0.46, 0.49] | 0.43 [0.42, 0.44] | 0.36 [0.34, 0.37] | 0.45 |
| Pong, ball hidden | 0.35 [0.31, 0.39] | 0.37 [0.36, 0.37] | 0.37 [0.36, 0.39] | 0.37 [0.36, 0.38] | 0.34 [0.33, 0.35] | 0.32 [0.31, 0.33] | 0.25 |

1. **The direction holds; the size shrinks.** With relative noise the real
   network is still worse than N0–N2 on bar (22.7° against 10.8–10.9°) and
   Pong (0.39 against 0.48), and worse than N3 on bar (16.4°). Holm p: bar
   ≤ 6e-6 against N0–N3, Pong 0.022 against N0–N2. The bar gap to N1 shrinks
   from 45° (26° in fresh runs) to 12°, as B1 predicted (22.8° there).
2. **The order is unchanged:** N0 ≈ N1 ≈ N2 > N3 > real > N4 on bar and Pong
   (on Pong the step from N3 to the real network is not significant).
   N4 is still the worst on every task, but the real network is no longer
   significantly better than it (p ≥ 0.067; with absolute noise it was, on
   Pong).
3. **Hidden-ball Pong no longer separates the networks** (Holm p ≥ 0.09):
   real 0.35, N0–N2 0.37, N3 0.34, N4 0.32. Every network now beats the eye
   alone (0.25); with absolute noise the real network did not (0.28 against
   0.30). Memory pays off once weak signals are not drowned.
4. **Reading all neurons still removes the gap:** every network within
   0.65° on bar, 0.02 on Pong and 0.015 on hidden-ball Pong. On bar the
   nulls cluster so tightly that the real network's deficit of 0.5–0.6° to
   N0–N2 is significant; with absolute noise the same happens against N0
   and N2.
5. **Weak recurrence wins under relative noise.** The real network chooses
   rho 0.25 on all three tasks (1–2 with absolute noise), and 38 of the 153
   descending readouts chose the lowest rho tried, 0.1 (11 of them N3 and
   10 N4; 18 on hidden-ball Pong). With relative noise a neuron's
   signal-to-noise ratio does not depend on how strongly it is driven, so
   weak recurrence costs nothing. A null at the edge could only do better
   with a wider sweep, so the gaps above are, if anything, underestimated;
   the comparisons with N4 could move.

## B1: does the gap survive other settings?

`experiments/wp2_robustness.py` reruns the bar task on the real network and
3 samples each of N1 and N3. It changes one setting at a time around the WP2
defaults (gain 5, leak alpha 0.3, readout noise 1e-3). Values are the mean
|angle| in degrees: lower is better, and the ideal controller gets 9.7°. All
networks share the first run's episodes, which are hard for the real network (see
"The real network in fresh runs").

| Setting | Real | N1 | N3 | Real − N1 | Real − N3 |
|---|---|---|---|---|---|
| default | 56.9 | 11.9 | 27.0 | +45.0 | +29.9 |
| gain 1 | 56.7 | 13.2 | 33.4 | +43.4 | +23.3 |
| gain 20 | 52.6 | 11.8 | 26.3 | +40.8 | +26.3 |
| alpha 0.1 (slower neurons) | 76.9 | 34.2 | 67.9 | +42.7 | +9.0 |
| alpha 0.6 (faster neurons) | 16.5 | 10.2 | 15.2 | +6.3 | +1.3 |
| noise 1e-5 | 25.3 | 10.2 | 18.7 | +15.1 | +6.6 |
| relative noise (10% of each neuron's own spread) | 22.8 | 11.1 | 16.5 | +11.7 | +6.3 |

**Answer.** The sign of the gap survives: the real wiring is worse in all
seven settings. Its size does not survive. Two modelling choices explain most
of it:

* **Neuron speed.** With alpha 0.6, the real network reaches 16.5°, within
  1.3° of N3 and 6.3° of N1.
* **The noise floor.** Lower or relative noise cuts the gap by about two
  thirds.

Gain hardly matters. These figures come from 3 null samples per family, so
read them as effect sizes, not tests.

**Rho below 0.5** (the third part of B1). When B1 was written, N1 picked the
lowest rho of the first sweep (0.5). The WP2 sweep now also tries 0.1 and
0.25, and on bar N0–N2 still pick 0.5 in 58 of 60 networks (20 per family).
So their best rho lies inside the grid, and the gap is not an artefact of
the sweep's lower edge.

## Why: distance and delay

`experiments/wp2_mechanism.py` covers the real network and samples of N0, N1,
N3 and N4. Its outputs are `results/wp2_paths.csv`,
`results/wp2_signal_by_distance.csv`, `results/wp2_lags.csv`,
`figures/wp2_mechanism.png` and `figures/wp2_lags.png`.

1. **The outputs are far from the eye.** Counted in links from the L1–L3
   inputs, the descending neurons are on average 3.6 steps away in the real
   network. They are 1.5 steps away in N0 and N1, 2.9 in N3, and 3.6 in N4,
   which keeps the real wiring. Degree-preserving rewiring links the eye's
   high out-degree neurons straight to outputs.
2. **Information fades per step at about the same rate everywhere.** The
   table gives the held-out R² of the ideal turn from equal-sized groups of
   neurons, noise-free, at each network's chosen rho.

   | Steps from the eye | 1 | 2 | 3 | 4 |
   |---|---|---|---|---|
   | real | 0.97 | 0.88 | 0.77 | 0.58 |
   | N1 | 0.98 | 0.93 | 0.82 | 0.53 |
   | N3 | 0.98 | 0.90 | 0.79 | 0.58 |
   | N4 | 0.94 | 0.80 | 0.55 | 0.12 |

   At equal distance, real and random wiring keep similar information, so
   the output gap is mainly a distance effect.
3. **Where inhibition sits matters.** N4 is the real wiring with the
   inhibitory neurons shuffled. It loses information much faster: R² 0.36 at
   the descending neurons, against 0.72 for the real network. This is a
   result in favour of the real wiring, and it matches WP1's finding that
   inhibition is not placed at random.
4. **The information arrives late.** We decoded the ideal turn at time t
   from the descending neurons at time t + lag, with WP2 noise.

   | | real | N1 | N3 | N4 |
   |---|---|---|---|---|
   | R² at lag 0 | 0.60 | 0.94 | 0.63 | 0.17 |
   | Best R² | 0.97 | 0.99 | 0.95 | 0.87 |
   | Lag of the best R² (steps) | 10 | 3 | 10 | 18 |

   The real outputs end up with almost all of the information, about 10
   steps late. That is roughly 3.6 steps of wiring times about 3 time steps
   per neuron at alpha 0.3. In closed-loop steering, a late signal overshoots.
   This explains why the real network steers worse than its open-loop R²
   suggests, and why alpha 0.6 shrinks the gap.

**Proposed reading for the report.** The real visual-to-motor pathway is
long, local and organised by region (WP1). Under simple, uniform dynamics its
outputs therefore react late, while random wiring is fast only because of
eye-to-output shortcuts that real brains do not have. The placement of
inhibition in the real wiring helps information survive along those long
paths.

## B4: memory capacity (done 15 Dec; rho sweep widened and relative noise added 16 Dec)

`experiments/wp2_memory.py` measures how well a linear readout recalls a
random full-screen flicker 1–30 steps back (Jaeger's memory capacity: the
sum of the held-out R² over the 30 delays). 10 nulls per family, at both
noise levels; full tables and tests in `results/wp2_memory_summary.txt`,
figures `figures/wp2_memory.png` (absolute noise) and
`figures/wp2_memory_relative.png` (relative noise).

Absolute noise 1e-3:

| Readout | real | N0 | N1 | N2 | N3 | N4 |
|---|---|---|---|---|---|---|
| all neurons | **6.50** | 5.17 | 4.61 | 4.69 | 4.29 | 5.99 |
| all neurons, delays 16–30 only | 2.24 | 1.51 | 1.40 | 1.38 | 1.20 | 1.93 |
| descending neurons | 4.51 | 5.08 | 5.02 | 5.12 | 2.82 | 2.17 |
| descending, delays 1–5 only | 0.97 | 1.92 | 1.92 | 1.98 | 0.58 | 0.29 |
| descending, delays 6–15 only | 1.82 | 1.66 | 1.64 | 1.67 | 1.18 | 1.00 |
| descending, delays 16–30 only | 1.71 | 1.49 | 1.47 | 1.47 | 1.06 | 0.88 |

Relative noise (10% of each neuron's own spread, as in the B2 rerun):

| Readout | real | N0 | N1 | N2 | N3 | N4 |
|---|---|---|---|---|---|---|
| all neurons | **6.49** | 5.11 | 4.60 | 4.68 | 4.74 | 5.95 |
| all neurons, delays 16–30 only | 2.24 | 1.49 | 1.40 | 1.38 | 1.35 | 1.87 |
| descending neurons | 4.17 | 4.57 | 4.58 | 4.64 | 4.41 | 3.63 |
| descending, delays 1–5 only | 1.20 | 1.65 | 1.66 | 1.73 | 1.54 | 0.92 |
| descending, delays 6–15 only | 1.66 | 1.50 | 1.51 | 1.53 | 1.57 | 1.52 |
| descending, delays 16–30 only | 1.31 | 1.41 | 1.41 | 1.38 | 1.30 | 1.19 |

Tests: Crawford–Howell, Holm-corrected over the five families of each
readout.

* **The real wiring holds the most memory, mostly thanks to its shape.**
  Read from all neurons, it beats every one of the 50 null networks. Against
  N0–N3 the gap is large (Holm p ≤ 0.0003). N4, which keeps the real links
  and shuffles only the signs, comes close: 5.99 on average, best 6.33. The
  real network is above all 10 N4 networks, but this gap is not significant
  (p = 0.06). So the extra memory comes from where the links run, and the
  real placement of inhibition adds a little. The extra lies at medium and
  long delays (2.24 for delays 16–30, N4 1.93, N0–N3 1.20–1.51): long,
  layered paths act as delay lines. Relative noise changes none of this:
  6.49 against 4.60–5.11 for N0–N3 (Holm p ≤ 1e-6) and 5.95 for N4
  (p = 0.06), again above all 50 nulls. Only N3 gains much (4.29 to 4.74,
  at a weaker gain), and it stays far below.
* **The real wiring needs a stronger gain to show it.** At both noise
  levels its memory peaks at rho 12 and N4's at rho 16–32, against rho 1–2
  for N0–N3. The long paths lose the signal unless each link amplifies it.
* **At the outputs it trades recent for older inputs.** The real descending
  neurons recall the last 5 steps half as well as N0–N2 (0.97 against
  1.92–1.98; with relative noise 1.20 against 1.65–1.73), because the
  information arrives about 10 steps late (see "Why" above). They recall
  delays 6–15 better than any null family at both noise levels; delays
  16–30 too, but only with absolute noise. With absolute noise they hold
  less than N0–N2 overall (p ≤ 0.0001) and more than N3 and N4
  (p ≤ 0.0002).
* **With relative noise, N3 and N4 recover at the outputs.** Their
  descending capacity rises from 2.82 to 4.41 (N3) and from 2.17 to 3.63
  (N4), and 49 of the 51 descending readouts now pick rho 1 (1–3 with
  absolute noise). The real network (4.17) is then level with N3
  (p = 0.49; 7 of the 10 N3 networks are above it), still below N0–N2
  (4.57–4.64; p ≤ 2e-5) and above N4 (p = 4e-5). So the real outputs
  beating N3 depends on the noise model; the all-neuron lead and the late
  arrival do not.
* **Placing inhibition matters at the outputs.** There, N4 keeps less than
  half the real network's capacity (2.17 against 4.51; with relative noise
  3.63 against 4.17).

How the run was set up: each readout picks its own rho and penalty (1–1e7)
on validation episodes. The rho sweep is 0.1–6 for every network. The real
network and N4 were still improving at rho 6 when read from all neurons
(N0–N3 peak at rho 1–2 and fall well before 6), so `wp2_memory.py edge`
swept those two families further, to rho 64, and updated the results file;
both now peak inside the sweep (`results/wp2_memory_edge.csv`). Before that
the real network's all-neuron capacity read 6.17 and N4's 4.80. The
relative-noise run got the same check (`edge 5 --relative`), again for the
real network and N4 only: 6.16 and 4.78 before, 6.49 and 5.95 after
(`results/wp2_memory_edge_relative.csv`). No readout at either noise level
now sits at an edge of the rho or penalty grid. The first run (14 Dec) let
the all-neuron readout inherit the descending rho and capped the penalty at
1e4; its numbers are superseded.

## B4: Pong decoding (done 15 Dec)

`experiments/wp2_decoding.py`; 10 nulls per family; full table in
`results/wp2_decoding_summary.txt`. Pong runs open loop: the paddle wanders
at random, independently of the ball, and linear readouts from the eye, the
descending neurons and all neurons decode the ball and paddle. Test R² of
the ball's horizontal position, hidden-ball game, scored only while the
ball is invisible:

| Readout | real | N0 | N1 | N2 | N3 | N4 |
|---|---|---|---|---|---|---|
| all neurons | 0.84 | 0.86 | 0.86 | 0.87 | 0.86 | 0.81 |
| descending neurons | 0.24 | 0.79 | 0.76 | 0.81 | 0.57 | 0.03 |

The eye alone gets −0.03 there: it knows nothing about a hidden ball.

* **Every network remembers the hidden ball.** Read from all neurons, real
  and random wiring alike recover its position (R² 0.81–0.87) and partly its
  speed (0.30–0.42) while the ball is invisible.
* **That memory reaches the real network's outputs poorly**, in the same
  order as the closed-loop tasks: N0–N2 > N3 > real > N4.
* With the ball visible, the eye gets 0.97 and the real descending readout
  0.64, so the outputs lag even without memory.

## Runs: all finished 16 Dec at 16:17

The run chain was stopped by hand on 15 Dec to free the Mac and restarted
on 16 Dec at 12:52. Each `run` step skips the networks already in its
results file, so nothing finished was redone. What ran, from the repo root:

1. `experiments/wp2_memory.py run 10 5` (15 Dec), then `edge 5` (16 Dec,
   22 min): memory capacity, absolute noise.
2. `experiments/wp2_relative.py run 10 6` (finished 16 Dec at 14:25): the
   B2 grid at relative noise, all 52 networks. `run 20 6` would extend it
   to 20 nulls per family (about 6 h).
3. `experiments/wp2_memory.py run 10 5 --relative` (16 Dec, 14:25–15:59),
   then `edge 5 --relative` (16:00–16:17): memory capacity, relative noise.

Then `wp2_memory.py report > results/wp2_memory_summary.txt`,
`wp2_relative.py report` and `wp2_figures.py all`. `wp2_memory.py` writes
its results to a temporary file and then renames it, so stopping it never
leaves a half-written file. The other scripts rewrite their CSV in place
after each network; back it up before stopping one by hand.

The runs are heavy: a memory worker peaks at about 2.2 GB, and the
relative-noise workers used 0.7–0.9 GB each. Close other big apps first,
or pass fewer workers.

## Figures

`experiments/wp2_figures.py` draws `figures/wp2_tasks.png` (real against 20
nulls per family, all three tasks, both readouts) from the result files.
`experiments/wp2_mechanism.py figures` redraws the mechanism and lag
figures. All WP2 figures share the palette in `experiments/wp2_style.py`.
`wp2_figures.py memory` draws `figures/wp2_memory.png` (capacity of every
network, and recall at each delay) and `wp2_figures.py decoding` draws
`figures/wp2_decoding.png` (the ball's position and speed decoded while it
is hidden). `wp2_figures.py all` draws all of these, plus the relative-noise
versions `figures/wp2_tasks_relative.png` and
`figures/wp2_memory_relative.png`.

## Next

* **All planned runs are done.** Nothing is running.
* **Optional:** extend the relative-noise grid below rho 0.1 for the nulls
  that chose 0.1 (finding 5 of the relative-noise section), or to 20 nulls
  per family with `wp2_relative.py run 20 6` (about 6 h).
* **Proposal:** also run the full grid with alpha 0.6, because neuron speed
  matters most (B1). To discuss in the team.
* **B5:** report sections, built on this note. Methods, function results
  and related work (with a checked reference list) are drafted in
  `notes/report_b5_draft.md`; the abstract and conclusion are still to
  write.
