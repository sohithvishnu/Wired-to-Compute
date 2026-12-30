# What WP3, WP4 and the follow-ups to WP2 found

Shivamm, 30 December 2026

This note explains the results of WP3 (damage), WP4 (biology and a second
brain), the follow-ups to WP2 and round 6 (RQ5: what is written in the wiring?)
in plain words. Every prediction was written down before its run
(`notes/wp3_wp4_plan.md`); section 13 sets all 68 against the results. WP2
itself is in `notes/wp2_function.md`.

## The story in ten sentences

1. WP2 showed that a model of the fly brain, built from its real wiring, steers
   worse than shuffled copies of itself.
2. The reason is distance: news from the eye passes 3.6 links on average before
   it reaches an output neuron (these carry the brain's commands to the body),
   against 1.5 in a shuffled copy.
3. A few random shortcuts repair the steering, the same rewiring without
   shortcuts does not, and a shuffled copy that keeps every neuron's distance
   from the eye steers as badly as the real brain.
4. The long routes do not come from short wires but from the *building plan*:
   the table that says how many links run from each cell type on each side to
   every other type.
5. The same table carries abilities that need no training: left and right
   outputs answer as mirror images, and an escape neuron depends only on the
   cells that detect approaching objects.
6. A new brain drawn at random from this table has these abilities too, even if
   the table comes from the other brain.
7. Shortcuts destroy them: rewiring 0.1% of the links costs 42% of the mirror
   symmetry.
8. So the wiring looks less like a general-purpose computer and more like a plan
   for a few inborn abilities, with slow routes as part of it.
9. Losing 0.1% of the neurons at random changes almost nothing; losing the 0.1%
   with the most traffic from the eye to the outputs nearly stops the steering,
   and training the readout again brings it back.
10. Nearly all of this holds in a second brain, a male from another laboratory,
    and under most other model settings; section 12 lists what failed and where
    we were wrong.

## Terms, copies and numbers

**Network.** Nodes are neurons; a link stands for at least five synapses (contact
points). We use the part of the brain between the eye and the *outputs*: 125,214
neurons with 1,256 outputs in the female brain (FlyWire), 139,282 with 1,301 in
the male (male CNS). The picture enters at cells L1 to L3, the first relay behind
the light sensors; this is the "eye" below. A *cell type* is a group of cells that
look alike and connect alike, with names such as LC4 or DNa02.

**Bar game.** The model has to turn the fly towards a dark bar. The error is the
mean angle between the two: 9.7° is the best possible, 85.4° is doing nothing. Only
a linear *readout* is trained, which turns the activity of the outputs into a turn.
The wiring is never trained.

**Noise.** The readout sees every output with a small error. Our main measure is
*relative noise*, 10% of each neuron's own spread. *Fixed noise*, the same size for
all neurons, drowns weak signals. For networks with long routes its numbers come
from one set of test episodes that is hard for them: the real female brain scored
56.9° there, but 37.5° on average over eight fresh runs (30.8° to 47.1°). With
relative noise the eight runs gave 23.2° (20.4° to 24.9°; first run 22.7°). Errors
without a comment are relative noise.

**Two brains.** In "22.7° / 22.6°" the first number is the female brain, the second
the male. A single number is the female.

**Copies.** Every result is compared with shuffled copies of the real network.

| Name | What stays as in the real brain |
|---|---|
| N0 | the number of neurons and links |
| N1 | N0, and every neuron's number of incoming and outgoing links |
| N2 | N1, and every sender's weights and signs (whether it excites or inhibits) |
| N3 | N1, and the number of links between every pair of brain regions |
| N4 | all links; only which neurons inhibit is shuffled |
| N5 | N2, and how long the links of every neuron are |
| N6 | N2, and the cell type and side of every receiver (the building plan) |
| N7 | N5 and N6 together |
| N8 | N2, and every neuron's distance from the eye, so no shortcut can appear |

**How sure?** There is one real brain per sex, so we ask how unusual it is among its
copies, with a t-test for one case against a small group (Crawford and Howell; not
corrected unless we say so). If we only count how many of n copies do as well, p cannot
fall below 1/(n + 1). Runs differ in their number of copies, so the same comparison can
come out slightly different from section to section.

Files are in `results/`, those of the male in `results/male/`. Where a figure and a
table differ, trust the table: some figures are older than the last copies.

## 1. Why does the real brain steer worse than its copies?

**Its outputs are far from the eye.** None of the 1,256 outputs has a direct link
from the eye. In N1, where every neuron keeps its number of links, 54% do. An output
is 3.61 / 3.36 links from the eye on average, in N1 1.46 / 1.32, in N3 2.87 / 2.69.
The error follows the same order: 22.7° / 22.6° in the real brain, 10.9° / 11.1° in
N1, 16.4° / 16.3° in N3. (5 copies each; male 10 of N1, 3 of N3. p < 0.0001 against
N1, p = 0.002 / 0.013 against N3.)

**A few shortcuts repair it.** We let a small random share of the real links swap
receivers (10 copies per share, male 3).

| Links rewired | 0 | 0.1% | 0.3% | 1% | 3% | 10% | all |
|---|---|---|---|---|---|---|---|
| Links from eye to outputs | 3.61 / 3.36 | 3.11 / – | 2.89 / 2.62 | 2.57 / 2.32 | 2.29 / 2.08 | 2.02 / 1.85 | 1.47 / 1.31 |
| Error | 22.7° / 22.6° | 18.5° / – | 15.5° / 15.9° | 13.8° / 13.0° | 12.2° / 11.9° | 11.5° / 11.3° | 10.9° / 11.1° |

Rewiring 0.3% closes 61% / 58% of the gap, 3% closes 89% / 93%. At 3%, 92% of the
clustering is still there and the links are only 4% / 11% longer in total. This is
the small-world effect of Watts and Strogatz: a few random links shorten all
distances long before the local structure is gone.

**The same rewiring without shortcuts does not.** As a control, links could only
move to a receiver as far from the eye as the old one. The error stays: 24.1° at 3%
(23.4° to 24.8°, 3 copies) instead of 12.2°, and 25.1° at 30%.

**Distance alone is enough.** N8 keeps the distances from the eye, shuffles the rest
and steers as badly as the real brain: 22.3° / 21.6° (5 / 3 copies; p = 0.77 / 0.61
for a difference). With fixed noise distance explains only 60% / 72% of the gap, but
those are the numbers from the hard episodes.

*Results:* `wp4_ladder.csv`, `wp2_paths.csv`, `wp2_shortcuts.csv`, `wp2_layers.csv`,
`wp2_repeats.csv`. *Figures:* `figures/metro.png`, `figures/wp2_mechanism.png`,
`figures/wp2_shortcuts.png` (male: `figures/male_wp2_shortcuts.png`),
`figures/wp2_repeats.png` (fresh runs).

## 2. Why are the routes so long?

**Not because wires are short.** That was our guess. N5 keeps the length of every
neuron's links (107 / 55 µm on average, against 257 / 245 µm in N1). But its outputs
are only 2.29 / 2.61 links from the eye, and its error is 13.9° / 16.2°. Short wires
explain 39% / 63% of the extra distance and 25% / 44% of the extra error.

**Because of the building plan.** In N6 a link may only move to another cell of the
same type on the same side. The long routes are back, and so is the poor steering
(p = 0.72 / 0.06 for a difference). News has to pass from stage to stage, because no
cell type of the eye is wired to an output type.

The last four columns of this table need no training; section 3 explains them.

| Network | Links from eye to outputs | Error | Mirror symmetry | DNa02 follows the bar | Escape answer left | Map of the view |
|---|---|---|---|---|---|---|
| **real** | 3.61 / 3.36 | 22.7° / 22.6° | 0.51 / 0.68 | 0.78 / 0.85 | 0% / 0% | 1.00 / 1.55 |
| N1 | 1.46 / 1.32 | 10.9° / 11.1° | −0.01 / 0.01 | 0.04 / 0.12 | 104% / 102% | 0.07 / −0.01 |
| N2 | 1.46 / 1.32 | 10.9° / 11.1° | 0.01 / 0.02 | −0.15 / −0.09 | 103% / 97% | 0.04 / 0.05 |
| N3 | 2.87 / 2.69 | 16.4° / 16.3° | 0.06 / 0.11 | 0.15 / 0.76 | 72% / 79% | 0.15 / −0.02 |
| N4 | 3.61 / – | 25.7° / – | −0.01 / – | −0.08 / – | 6% / – | 1.00 / – |
| N5 | 2.29 / 2.61 | 13.9° / 16.2° | 0.01 / 0.09 | 0.20 / 0.68 | 93% / 61% | 0.14 / 0.30 |
| **N6** | 3.61 / 3.36 | 23.6° / 21.2° | 0.54 / 0.74 | 0.75 / 0.92 | 0% / 0% | 0.03 / −0.07 |
| N7 | 3.61 / 3.36 | 22.5° / 22.8° | 0.48 / 0.70 | 0.81 / 0.82 | 0% / 0% | 0.90 / 1.57 |
| N8 | 3.61 / 3.36 | 22.3° / 21.6° | 0.00 / 0.06 | 0.14 / −0.21 | 101% / 95% | 0.08 / 0.04 |

(Female 5 copies each; male 10 of N1 and N2, 3 of the others, N4 not run. "0%" means
below 0.2%.)

Cell types and sides bring back everything except the map. N4 shows that the signs
matter too: with the inhibiting neurons shuffled, the symmetry is gone. One caution:
56% / 53% of the links in N6 and 85% / 91% in N7 stay in place, because many types have
only a few cells. Section 4 repeats the test with brains in which every partner is
drawn anew, with the same result.

*Results:* `wp4_ladder.csv`, `wp2_wire.csv`. *Figures:* `figures/wp4_ladder.png` (male:
`figures/male_wp4_ladder.png`).

## 3. What can the wiring do without any training?

Here not even a readout is trained. We show the eye a picture and look at single
outputs whose job is known from real flies.

**Left and right answer as mirror images.** We put a bar at 30 places and compare
every right output with the mirror image of its left partner. The median correlation
is 0.51 / 0.68 (378 / 362 types). None of 50 copies (10 each of N0 to N4) gets above
0.11 / 0.15 (p = 0.02, the smallest possible). If all outputs simply rose and fell
together, a wrong partner would look just as alike. It does not: wrong partners score
0.00 / 0.02. In N1 to N3 true and wrong partners differ by 0.04 at most (5 copies
each).

**There is an escape line.** The output DNp01, the "giant fibre", makes a fly jump
away. It answers a growing dark disc more strongly than 99% of all outputs. Without
LPLC2 and LC4, two cell types known to detect approaching objects, 0.04% / 0.1% of
the answer is left; without as many random visual cells, all of it. Copies do not
need these two types: about 100% is left in N0 to N2, 72% / 81% in N3 (10 each).

**DNa02 follows the bar, with weak spots.** DNa02 turns a fly to its own side, and
here it is more active on the side of the bar (correlation 0.78 / 0.85). None of 50
female copies does as well (best 0.58), but 4 of 50 male copies do. At twice the
coupling strength (how strongly neurons drive each other) only 0.16 / 0.20 is left,
and with ten synapses per link nothing (−0.10). DNa01, another steering neuron,
prefers the wrong side (−0.61 / −0.86). A fly that simply turns to the side of the
more active DNa02 does no better than doing nothing (85.7°; 69.2° once we tune how
hard it turns).

**There is a map of the field of view.** Every LC4 cell looks in one direction. Cells
that look back have more contacts with the output DNp11 (correlation +0.60 / +0.77),
cells that look forward with DNp02 (−0.40 / −0.78), as in real flies (Dombrovski et
al. 2023). The map score in the table is the difference of the two. The building plan
loses it, because it does not say which cell of a type connects. With link lengths
added it is back (N7). The answers of the two outputs to a disc from the front or
from behind, though, do not differ clearly from those of the copies (p = 0.35 / 0.16).

**Seeing motion needs the speed of the cells.** T4 and T5 are the fly's motion
detectors; each of their eight types prefers one of four directions (Maisak et al.
2013). In our model all neurons are equally fast, and the detectors prefer their known
direction by only 0.5% / 1.7%. But a motion detector has to compare a fast signal with
a slow one. Of its measured input types five are fast and three are slow (Arenz et al.
2017). So we made the three slow ones three times slower and changed nothing else.

| Preference for the known direction | Female | Male | Male, ten synapses per link |
|---|---|---|---|
| Measured speeds | +1.2%, 8 of 8 types | +6.2%, 8 of 8 | +4.8%, 8 of 8 |
| Control: the fast ones slowed instead | −1.7%, 1 of 8 | −6.2%, 0 of 8 | −3.9%, 0 of 8 |
| Copies, lowest to highest | −0.5 to +0.5% | −0.3 to +2.7% | −0.4 to +0.3% |
| Number of copies; p (the smallest possible) | 30; 0.03 | 42; 0.02 | 15; 0.06 |

The wiring has the right layout for seeing motion, but the speeds are not in the
wiring diagram. The plan alone gives no preference (N6: −0.1% / 0.0%), N7 gives none
in the female and 2.6 of the 6.2% in the male. The preference is small compared with
real cells. In the male it is not stable either: at twice the coupling strength it
falls to 2.8% (4 of 8 types), and with ten synapses per link on top of that it even
turns round (−2.2%).

*Results:* `wp4_innate.csv`, `wp4_mirror.csv`, `wp4_steering.csv`, `wp4_lc4.csv`,
`wp4_direction.csv`, `wp4_speeds.csv`. *Figures:* `figures/wp4_innate.png`,
`figures/wp4_mirror.png` (true and wrong partners), `figures/wp4_tuning.png` (DNa02),
`figures/wp4_escape.png` (map), `figures/wp4_detectors.png` (motion, equal speeds),
`figures/wp4_speeds.png` (measured speeds; male: `figures/male_wp4_speeds.png`).

## 4. How short can the building plan be, and does it fit another brain? (RQ5)

**How coarse may it be?** The plan is a table of groups and the number of links between
them, in network science a *stochastic block model*. N6 has about 17,000 groups. We
merged types with similar wiring into fewer groups and shuffled the links within each
plan (female; 3 copies per plan, N6 5). Only the "broad classes" are ready-made groups
of the FlyWire data, such as output neurons or cells that link eye and brain.

| Groups per side | Links from eye to outputs | Error | Mirror symmetry | DNa02 | Escape answer left | Million bits: plan + open = total |
|---|---|---|---|---|---|---|
| side only | 1.55 | 11.1° | 0.01 | 0.16 | 99% | 0.0 + 36.0 = 36.0 |
| broad classes, 25 in all | 3.14 | 20.1° | 0.06 | −0.14 | 80% | 0.0 + 32.5 = 32.6 |
| 30 | 2.92 | 16.5° | 0.05 | 0.43 | 53% | 0.1 + 29.9 = 29.9 |
| 100 | 3.13 | 17.4° | 0.06 | 0.02 | 23% | 0.4 + 27.7 = 28.1 |
| 300 | 3.23 | 16.7° | 0.20 | 0.68 | 10% | 1.7 + 25.5 = **27.2** |
| 1,000 | 3.57 | 25.3° | 0.38 | 0.72 | 0.5% | 6.6 + 22.3 = 28.8 |
| 3,000 | 3.59 | 26.4° | 0.52 | 0.73 | 0% | 14.0 + 18.1 = 32.1 |
| all types (N6) | 3.61 | 23.6° | 0.54 | 0.75 | 0% | 21.9 + 11.7 = 33.5 |
| real brain | 3.61 | 22.7° | 0.51 | 0.78 | 0% | |

Every ability needs its own level of detail. The escape line comes back first (100 to
300 groups), then DNa02 (300; with fewer groups it changes from copy to copy), then the
full routes and the poor steering (1,000). Mirror symmetry needs most: 1,000 groups give
three quarters of it, 3,000 all of it. The map never comes back. We had expected another
order (predictions 52 to 54).

**The shortest description.** The last column counts the bits needed to write the
wiring down: the table, plus what it leaves open (which single cells connect). The
total is smallest with 300 groups per side, a standard way to choose the number of
groups (Peixoto 2014). The untrained abilities need a finer plan than that.

**A brain drawn from the other sex's plan.** This is the strongest test. We kept only
the table and drew every link anew, with a random sender and a random receiver of the
right type and side. The table came from the brain itself or from the other brain (3
copies each). We used only types that both brains have, 94–95% of the neurons, so the
real brains score slightly differently here.

| Cells | Wiring | Links from eye to outputs | Error | Mirror symmetry (range) | DNa02 | Escape answer left |
|---|---|---|---|---|---|---|
| female | real | 3.61 | 22.7° | 0.50 | 0.65 | 0% |
| female | drawn from the female plan | 3.61 | 21.7° | 0.52 (0.49–0.53) | 0.39 | 0% |
| female | drawn from the male plan | 3.32 | 20.4° | **0.76** (0.75–0.77) | 0.30 | 0% |
| male | real | 3.36 | 24.4° | 0.70 | 0.50 | 0% |
| male | drawn from the male plan | 3.32 | 21.3° | 0.69 (0.64–0.75) | 0.45 | 0% |
| male | drawn from the female plan | 3.65 | 22.7° | **0.34** (0.26–0.42) | 0.40 | 0.3% |

In N1 copies of the same cells the symmetry is 0.0 and about 100% of the escape
answer is left. So the table alone is enough for the long routes, the poor steering,
the symmetry and the escape line, and it works in the other brain too. How symmetrical
a brain is follows its plan, not its cells. DNa02 is weaker in every drawn brain. With
one animal per sex, this compares two plans, not "females" and "males".

*Results:* `wp4_plan_levels.csv`, `wp4_plan_bits.csv`, `wp4_plan_transfer.csv`.
*Figures:* `figures/wp4_plan.png`, `figures/wp4_transfer.png`.

## 5. What do shortcuts cost?

If a few random links repair the steering, why does the brain not have them? We gave
rewired networks like those of section 1 the tests that need no training (5 copies per
share, male 3).

| Links rewired | 0 | 0.1% | 0.3% | 1% | 3% | 10% | all |
|---|---|---|---|---|---|---|---|
| Steering gap closed | 0% | 35% / – | 61% / 58% | 76% / 84% | 89% / 93% | 95% / 98% | 100% |
| Mirror symmetry | 0.51 / 0.68 | 0.29 / – | 0.17 / 0.25 | 0.08 / 0.13 | 0.05 / 0.06 | 0.03 / 0.00 | 0.01 / −0.01 |
| DNa02 follows the bar | 0.78 / 0.85 | 0.67 / – | 0.61 / 0.82 | 0.24 / 0.37 | 0.17 / 0.25 | 0.05 / 0.51 | −0.15 / −0.16 |
| Escape answer left | 0% / 0% | 0% / – | 0% / 0% | 4% / 0% | 2% / 3% | 4% / 10% | 103% / 98% |
| Map of the view | 1.00 / 1.55 | 1.00 / – | 1.00 / 1.51 | 0.99 / 1.53 | 0.96 / 1.49 | 0.84 / 1.34 | 0.04 / 0.06 |

Mirror symmetry goes first. The escape line and the map last longer, because they are
one link long and a random link rarely hits them; at 30% (female only) 57% of the escape
answer is left. The layout for motion lasts as long (at 3%: 1.1% / 5.9% preference with
measured speeds). No share gives both: wherever half of the steering gap is closed,
about two thirds of the symmetry or more is gone. This shows a cost in our model. It
does not prove that evolution avoided shortcuts because of it.

*Results:* `wp4_price.csv`, `wp2_shortcuts.csv`. *Figure:* `figures/wp4_price.png`.

## 6. Is it a law of distance? The same task through six senses

If distance is the reason, it must hold for every sense. A source moves around the
fly, one side of a sense feels more of it, and the readout turns the fly towards it.
Only the neurons that receive the input differ. (Best possible 11.2°, doing nothing
89.1°; 3 / 2 copies of N2.)

| Sense | Extra links to the outputs (real minus N2) | Extra error (real minus N2) |
|---|---|---|
| sight | 2.14 / 2.04 | 4.7° / 3.9° |
| smell | 1.45 / 1.56 | 2.4° / 1.6° |
| warmth and moisture | 0.97 / 0.89 | 1.5° / 1.3° |
| taste | 0.94 / 0.81 | 0.3° / 0.4° |
| touch and hearing | 0.23 / 0.20 | 0.0° / −0.4° |
| body, through the nerve cord | −0.33 / −0.25 | 0.2° / 0.1° |

The more extra links, the larger the extra error: rank correlation 0.94 in both brains
(p = 0.02 if all orders of six senses are counted). Through the neurons that come up
from the body, one link from the outputs, the real brain steers as well as N2 (13.3°
against 13.1°; male 13.0° against 12.9°). So it is not a bad network in general. It is
slow where its routes are long.

**Against N3 the rule is weaker.** In the female N3 steers better through every sense,
by 0.5° to 2.2°, even through the body, where both are equally far from the outputs; in
the male it does so through five of six. The rank correlation is 0.54 / 0.89 (p = 0.30 /
0.03). So distance does not explain all of the gap to N3.

*Results:* `wp2_senses.csv`, `wp3_senses.csv`. *Figures:* `figures/wp2_six_senses.png`,
`figures/wp3_senses.png` (distances).

## 7. One readout for two brains

Can a readout trained on one brain steer the other? It sees one number per output type
and side (430 shared types). The receiving brain is not trained; only the size of its
activity is adjusted. The first attempt failed (96° and 91°): the readout was tuned too
finely to its own brain. For the second we chose, on the first brain alone, the readout
that still works when moved to the other half of that brain. Noise, episodes and
predictions were new.

| | Female readout in the male brain | Male readout in the female brain |
|---|---|---|
| in its own brain, for comparison | 32.4° | 30.6° |
| **in the other brain** | **55.5°** | **44.8°** |
| 20 readouts with shuffled type names: mean, best | 81°, 64° | 92°, 67° |
| left and right exchanged | 125° | 123° |
| in N6 copies of the other brain (3) | 43.7° | 44.7° |
| in N1 copies of the other brain (5) | 72.6° | 84.4° |

None of the 20 readouts with shuffled names is as good (p cannot be smaller than 0.05
here; the t-test gives 0.06 / 0.002). So an output type means roughly the same in both
brains, and the building plan carries this meaning. It is a rough code: the moved
readout is clearly worse than at home.

*Results:* `wp4_transplant_second.csv` (first attempt: `wp4_transplant.csv`).
*Figure:* `figures/wp4_swap.png`.

## 8. What does steering depend on?

The readout is trained once on the intact brain (23.1°). Then neurons between the eye
and the outputs are silenced.

**Few neurons carry it.** We estimated for every neuron how much the turn changes
without it (checked exactly for 197 neurons, r = 1.00). The top 0.1% carry 61% / 68% of
the whole effect, the top 1% 90% / 92%. In N1 the top 0.1% carry 31%, in N3 48% (5
copies each).

**Traffic counts more than size.** *Flow* is how much of the activity on its way from
the eye to the outputs passes through a neuron, computed from the wiring alone.
*Bridges* have links into many communities.

| Silenced | Random sets: mean (worst) | Highest flow | Bridges | Betweenness | Most links |
|---|---|---|---|---|---|
| female, 0.1% | 24.3° (33.9°) | 70.8° | 75.9° | 42.6° | 25.9° |
| female, 1% | 37.1° (79.7°) | 82.4° | 84.9° | 91.6° | 72.7° |
| male, 0.1% | 23.4° (27.6°) | 71.6° | 89.8° | 77.3° | 38.3° |
| male, 1% | 36.1° (90.4°) | 91.1° | 78.8° | 90.0° | 70.0° |

In the female, flow, bridges and betweenness hurt more than all 123 random sets, from
0.1% to 1% (p = 0.008, the smallest possible). The number of links is weaker: at 1%, 6
of 123 random sets are as bad. Strength and PageRank at 1% do no more harm than random
sets (43° and 45°). The male has 23 random sets per size; at 1% flow is worse than all
of them, the other three are not. Flow also predicts the effect of a single neuron
better (rank correlation 0.70 / 0.61) than its number of links (0.35 / 0.15). For
neurons left out of the fit, all 13 measures explain 75% of the differences, flow alone
55%, the seven hub measures 26%. Exciting and inhibiting neurons matter alike (44° and
43° at 1%, 3 sets each).

The same loss of 1% by flow hardly touches N1 (from 10.9° to 14.3°) but ruins N3 (from
16.7° to 81.1°; 6 copies each). So the weakness comes with the division into regions.

**Training repairs it.** With the readout trained again on the damaged brain, the loss
of the 1% with the highest flow leaves 27.2° / 27.0° instead of 82.4° / 91.1°. The
information still arrives by other routes.

**A second injury can repair the first.** We silenced the 16 most harmful cell types in
pairs. In 27 of 120 pairs the fly steers at least 5° better without both types than
without either one: without LPT49 the error is 71°, without LC4 64°, without both 28°.
The turn is a small difference between large opposing pulls, which add up to 64 times
the turn (N1 23, N3 47, N4 61; 3 copies each). All 27 pairs push the turn in opposite
directions, and the sum of the two single effects predicts the error of a pair (rank
correlation 0.69). Motter (2010) calls this a synthetic rescue. The motion detectors
behave alike: 86° without T4, 76° without T5, 35° without both. Real flies without both
also still turn to a bar, only less well (Bahl et al. 2013). Silencing the same type on
the other side as well never helped (0 of 25 types).

**A few per cent of the brain are enough.** We kept only the 3% of inner neurons with
the highest flow and trained the readout again: 25.4°, against 22.7° for the whole
brain. The 3% with the most links reach 31.2°, 3% at random 34.5° to 46.5° (3 draws).
With 10% even random neurons do well (27.0°).

**The network itself holds together.** When neurons go at random, the largest strongly
connected part shrinks as the formula for random graphs says, to within one percentage
point. Without the 30% with the most links, 35% / 62% of the network stay in one piece,
after random loss 66% / 70%. The real brain is more sensitive here than N1 (51% / 66%)
and N3 (46% / 66%; 10 / 3 copies, p < 0.001). Weak links hold it together: without the
weakest 90% of the links 18% / 29% stay connected, without a random 90% 39% / 63%. The
routes last longer: with those 30% of the hubs gone the eye still reaches 91% / 99% of
the outputs. Function breaks long before structure. Without the 1% with the highest
flow, 93% of the neurons are still in one piece, but the steering is almost gone
(82.4°).

*Results:* `wp3_neurons.csv.gz`, `wp3_concentration.csv`, `wp3_lesions.csv`,
`wp3_draws.csv`, `wp3_extra.csv`, `wp3_prediction.csv`, `wp3_rescue.csv`,
`wp3_balance.csv`, `wp3_minimal.csv`, `wp3_percolation.csv`, `wp3_theory.csv`.
*Figures:* `figures/wp3_neurons.png`, `figures/wp3_fragility.png`,
`figures/wp3_celltypes.png`, `figures/wp3_rescue.png` (two injuries),
`figures/wp3_minimal.png`, `figures/wp3_resilience.png` (network and steering),
`figures/portrait_female.jpg` (the 0.1%).

## 9. The male brain as a second animal

Another animal, the other sex, another microscope, another team; the same code and
settings.

* **Same structure.** Two-way links are 43 / 56 times as common as in N1 and clustering
  is 19 / 23 times as high. In neither brain do the biggest hubs form a rich club (20 /
  5 copies).
* **Same results.** Sections 1 to 8 point the same way in both brains wherever both
  were run.
* **Same types.** 7,197 cell types exist in both. A type gets its input from nearly the
  same types (similarity 0.86; the left and right half of one brain reach 0.92 / 0.93,
  chance 0). The types that matter most for steering agree too (rank correlation 0.84;
  29 of the top 50 are the same).
* **Differences.** The male has more mirror symmetry (0.68 against 0.51) and a stronger
  motion preference (6.2% against 1.2%), and its DNa02 is not special compared with N3
  (0.85 against 0.76). We cannot tell whether sex, the single animal or the method is
  the reason: the male data contain about twice as many synapses.

*Results:* `male/structure_compared.csv`, `male/wp4_matched_summary.csv`. *Figures:*
`figures/wp4_twobrains.png`, `figures/replication.png`, `figures/portrait_male.jpg`.

## 10. Do the results depend on our choices?

* **80 random settings** of coupling strength, neuron speed, input gain and noise (3
  copies each of N1, N3, N4). "Equally strong coupling" can mean the same total input
  per neuron or the same spectral radius, as in WP2; we ran 40 settings of each kind.
  The real brain steers worse than N1 in 40 and 28 of them (than N3 in 33 and 25). It
  has more mirror symmetry than N1 in 37 and 39, the escape line in 40 and 40, the
  better DNa02 in 33 and 37. So the untrained abilities are robust, while "random wiring
  steers better" holds for most settings, not for all.
* **Glutamate** counts as inhibiting in our model, which is an assumption. If it
  excites, the real brain still steers worse (25.7°, N1 11.1°, N3 16.4°) and keeps its
  escape line. But its symmetry is no longer special: 0.62, against 0.39 in N1, 0.59 in
  N2 and 0.79 in N3. In the copies most of this is outputs rising and falling together:
  true minus wrong partner is 0.00, 0.01 and 0.12, in the real brain 0.40. (3 copies,
  partner test 5.)
* **Ten synapses per link.** The real brain steers at 27.1° (N1 10.9°, N3 17.1°). The
  symmetry falls to 0.24 (copies at most 0.01), 4% of the escape answer is left (copies
  at least 93%), and DNa02 fails. (3 copies.)
* **An eye twice as blurred or twice as sharp** changes nothing: 23.4° and 24.5° (copies
  at most 17.9°), symmetry 0.56 and 0.46 (at most 0.06), escape 0%. (3 copies.)
* **Lost synapses.** With 20% of all synapses lost at random, the symmetry is 0.37 to
  0.48 (5 draws), DNa02 0.75 to 0.81, and less than 0.1% of the escape answer is left.

*Results:* `wp4_settings_summary.csv`, `glutamate_excitatory/`, `threshold_10/`,
`eye_10/`, `eye_2.5/`, `wp4_errors.csv`. *Figures:* `figures/robustness.png` (all checks at
a glance), `figures/wp4_settings.png`, `figures/wp4_errors.png`.

## 11. Memory

The eye sees a random flicker, and we ask how well the activity still shows what
happened 1 to 30 steps ago (memory capacity, higher is better). Read from all neurons,
the real brain holds 6.5, more than each of 50 copies: N0 to N3 hold 4.3 to 5.2 (p <
0.001 after correction), N4 holds 6.0 (p = 0.06). So the memory comes from where the
links run. At the outputs the real brain holds less than N0 to N2 (4.5 against 5.0 to
5.1). Shortcuts do not cost memory: with 0.3 to 10% of the links rewired it stays at 6.4
to 6.5. N5 holds 4.8, N6 6.0 (2 copies each). Female only, fixed noise.

*Results:* `wp2_memory.csv`, `wp2_memory_summary.txt`, `wp2_tradeoff.csv`. *Figures:*
`figures/wp2_memory.png`, `figures/wp2_tradeoff.png`.

## 12. What did not work, or went against us

* **Tasks that flies evolved for (H6).** At chasing a small target the real brain is
  again worse than N1 (40.6° / 30.7° against 17.7° / 15.3°; 6 / 3 copies). The speed of
  stripes rotating around the fly can hardly be read from its outputs (R² 0.004, against
  0.19 to 0.33 in N1 to N3).
* **Learning speed.** We expected a head start with little training. With three examples
  the real brain is at 76° and N1 at 48° (5 copies), and it never catches up. Starting
  from the DNa02 rule does not help (78°).
* **LC10 and chasing.** Male flies need the LC10 cells to chase (Ribeiro et al. 2018).
  In our model, tested in the female brain, silencing them changes nothing (40.0° against
  40.6°). Silencing LC4 and LPLC2 does (55.5°, worse than 19 of 20 random sets).
* **DNa02** has weak spots (section 3), and the trained readout does not lean on it
  either: its weight is below the middle of all outputs.
* **Driver neurons.** In theory the degrees decide how many neurons one must drive to
  control a network (Liu, Slotine and Barabási 2011). Here they do not: 16.3% in the real
  brain, 4.3% in N1, 16.2% with the building plan (3 copies each).
* **The first shared readout** failed (section 7), and single output types answer less
  alike in the two brains than we expected (median correlation 0.26 instead of 0.5).
* **A claim we withdrew.** We first wrote that the real brain is worse than N3 at Pong
  with fixed noise. Sohith's computer gave 0.31 instead of 0.27 for the share of
  returned balls, so we repeated it: over eight fresh runs the real brain has 0.33 and
  N3 0.34 (p = 0.86). It stays worse than N0 to N2 (0.46 to 0.47) and better than N4
  (0.21). With relative noise it is a little below N3 (0.37 against 0.43, corrected p =
  0.03), but those copies played other games, so we do not rely on it.
* **An unlucky run.** The 56.9° at the bar game with fixed noise was one bad draw; eight
  fresh runs give 37.5°. That is still worse than each of the 80 copies of N0 to N3 in
  the first episodes (at most 30.6°), but the gap is much smaller than we first wrote.
* **A mistake.** The first memory test of N5 and N6 had measured the wiring of another
  network. It is fixed, covered by a test and measured again. No other result was
  affected.

Short wires as the reason for long routes (section 2) and our guesses about the plan
(section 4) were wrong as well.

*Results:* `wp5_flytasks.csv`, `wp5_motion.csv`, `wp5_rely.csv`, `wp4_learning.csv`,
`wp3_control.csv`, `wp4_transplant_tuning.csv`, `wp2_pong_repeat.csv`, `wp2_repeats.csv`.
*Figures:* `figures/wp5_flytasks.png`, `figures/wp4_learning.png`.

## 13. All 68 predictions

33 came out right, 19 half, 15 wrong, and 1 is undecided. Numbers 8 and 21 are the
same prediction made twice. "Half" means that one part held and another did not.
"Fixed" marks fixed noise.

| No. | Prediction | Result | Verdict |
|---|---|---|---|
| 1 | DNa02 is more active on the side of the bar | 0.78 / 0.85; weak at double coupling (0.16 / 0.20), gone with ten synapses (−0.10) | half |
| 2 | Left and right outputs are mirror images, not in N0–N2; N3 lies between | 0.51 / 0.68; N0–N2 at most 0.02; N3 0.06 / 0.11 | right |
| 3 | The rule "turn to the side of the more active steering neuron" beats doing nothing and beats the copies | 85.7° (nothing: 85.4°); once tuned 69.2°, better than all 50 copies | half |
| 4 | A growing disc drives DNp01 more than most outputs, through LPLC2 and LC4 | more than 99% of the outputs; 0.04% / 0.1% left without the two | right |
| 5 | The trained readout puts large weights on DNa01 and DNa02, opposite left and right | not large: 61% of the outputs weigh more than DNa02, 23% more than DNa01; the signs are opposite, but so they are in 27 (DNa02) and 34 (DNa01) of 50 copies | wrong |
| 6 | Rewiring 3% or less closes most of the steering gap | 89% / 93% closed at 3% | right |
| 7 | Real links are much shorter than in N0–N2; N3 lies between | 107 µm, N0–N2 257–288, N3 123 (male 54, N1 245, N3 86) | right |
| 8 | A copy with the same link lengths (N5) has outputs almost as far away and steers almost as badly | 2.29 / 2.61 links (real 3.61 / 3.36); 13.9° / 16.2° (real 22.7° / 22.6°) | wrong |
| 9 | Removing hubs breaks the routes and the largest connected part sooner than random loss | 30% removed: 35% / 62% in one piece (random 66% / 70%); 91% / 99% of the outputs reached (random 99% / 100%) | right |
| 10 | Removing the weakest links first breaks the network sooner than random links | 90% removed: 18% / 29% in one piece (random 39% / 63%) | right |
| 11 | Silencing hubs or bridges hurts far more than silencing random neurons | 1% silenced: bridges 85°, most links 73°, random 37° | right |
| 12 | A few network measures predict most of the damage | 13 measures explain 75%, flow alone 55%, hub measures alone 26% | right |
| 13 | Male structure: two-way links and clustering at least 10 times N1, no rich club, mixed two-way pairs above N4, excitatory ones below | 56 and 23 times; no rich club; 1.5 and 0.4 times N4 | right |
| 14 | Male: steers worse than N1–N3, outputs farther away | 22.6° against 11.1°, 11.1° and 16.3°; 3.36 links against 1.32, 1.32 and 2.69 | right |
| 15 | Male: the same untrained abilities | symmetry 0.68, DNa02 0.85, 0.1% of the escape answer left | right |
| 16 | Male: 3% rewired closes most of the gap; hubs hurt more than random neurons | 93% closed; 1% by links 70°, by flow 91°, random 36° | right |
| 17 | DNp02 answers more to threats from the front, DNp11 to those from behind; copies show no such order | the contacts do in both brains; the answers differ by 0.15 / 0.91, but copies reach as much (p = 0.35 / 0.16) | half |
| 18 | Each of eight motion detector types answers most to its known direction (all cells equally fast) | 4 of 8 in both brains, chance is 2 | half |
| 19 | In at least 90% of random settings: steers worse than N1, more symmetry, better escape line | of 40 + 40 settings: steers worse in 40 + 28, more symmetry in 37 + 39, escape line in 40 + 40 | half |
| 20 | Random wiring overtakes the real brain after a few dozen examples; starting from the DNa02 rule helps the real one | random wiring leads from three examples on (48° against 76°); no help | wrong |
| 21 | As 8: short wires explain the long routes | see 8 | wrong |
| 22 | The shortcuts that repair steering cost half of the lead in memory | 6.4–6.5, real 6.5: no loss | wrong |
| 23 | Silencing 1% by links or by flow is worse than each of 20 random sets | flow yes (none of 123 as bad), links no (6 of 123) | half |
| 24 | Flies without T4 and T5 still turn to a bar, only less well; the model may disagree | without both 35° (intact 23°), as in the fly; without T4 alone 86°, without T5 alone 76°: steering gone | half |
| 25 | The real brain compares better on fly tasks: chasing, rotating stripes (H6) | chasing 40.6° against 17.7° in N1; stripes R² 0.004 against 0.19–0.33 | wrong |
| 26 | N6 brings back the long routes, half of the symmetry, the escape line and DNa02, but no maps | 3.61 / 3.36 links; 0.54 / 0.74; 0% / 0%; 0.75 / 0.92; map 0.03 / −0.07 | right |
| 27 | N7 brings the maps back to at least 80% | map of the view 0.90 of 1.00 / 1.57 of 1.55; motion 0.05 of 0.48% / 0.70 of 1.71% | half |
| 28 | N6 steers as badly as the real brain or worse | 23.6° against 22.7°; male 21.2° against 22.6° | half |
| 29 | Random loss follows the formula within 2 points in N1; the real brain falls below it | N1 within 0.1 points; the real brain 0.1 to 0.9 points below | right |
| 30 | Driver neurons: real brain and N1 differ by less than a tenth | 16.3% against 4.3% | wrong |
| 31 | The eye is farthest from the outputs, with the largest excess over random | 3.61 links, next smell 3.25; excess 2.2 against 1.5 | right |
| 32 | Losing 20% of the synapses changes nothing: symmetry above 0.4, DNa02 above 0.6, escape below 5% | 0.37 to 0.48 (one of five draws too low); 0.75 to 0.81; below 0.1% | half |
| 33 | The male wiring chases better than the female, each against its own copies | 30.7° against 15.3° (female 40.6° against 17.7°): yes; fixed 55.5° against 17.7° (52.3° against 20.0°): no | undecided |
| 34 | At least one in ten pairs of injuries is a repair | 27 of 120 | right |
| 35 | The sum of two single effects predicts the error of the pair (r above 0.5) | 0.69 | right |
| 36 | Silencing the second side as well helps for at least half of the types | 0 of 25 | wrong |
| 37 | Measured speeds: 8 of 8 types right, preference at least three times larger, N1–N3 around zero | 8 of 8 in both; 2.4 / 3.6 times; N1–N3 within 0.2% of zero | half |
| 38 | Swapped speeds turn the preference round | −1.7% / −6.2% | right |
| 39 | The opposing pulls are at least twice as large as in N1 | outputs 64 against 23, cell types 4.0 against 0.25 | right |
| 40 | N8 steers badly: at least 40° fixed, 18° relative | 38.9° / 40.0° fixed; 22.3° / 21.6° relative | half |
| 41 | Rewiring 3% without shortcuts does not repair (above 40° fixed) | 48.4° | right |
| 42 | N8 has lost the untrained abilities | symmetry 0.00 / 0.06; 101% / 95% of the escape answer left | right |
| 43 | The 3% with the highest flow steer within 5° of the whole brain; 3% at random stay above 60° | 25.4° against 22.7°; random 40.9° | half |
| 44 | The 3% with the most links do worse than those with the most flow | 31.2° against 25.4° | right |
| 45 | A readout trained on one brain steers the other (below 60°) | 96° and 91° | wrong |
| 46 | It fails with shuffled names and in N1 (above 75°) and turns away with sides exchanged (above 95°) | 87° and 85°; N1 67° and 124°; 118° and 102° | half |
| 47 | Output types answer a bar alike in both brains (median above 0.5) | 0.26 | wrong |
| 48 | Pong: fewer balls than N3, more than N4 | fixed: 0.33 against 0.34 (p = 0.86) and 0.21 (p < 0.0001) | half |
| 49 | 3% rewired leaves less than half of the symmetry | 0.05 of 0.51 / 0.06 of 0.68 | right |
| 50 | 3% rewired leaves the escape line (below 20% without the detectors) | 2% / 3% | right |
| 51 | No share of shortcuts gives both good steering and symmetry | where half of the gap is closed, at least 63% of the symmetry is gone | right |
| 52 | 100 groups per side bring back 80% of the long routes and the poor steering | 78% and 55% | wrong |
| 53 | Sides and super classes (25 broad groups) bring back half of the symmetry | 0.06 of 0.51 | wrong |
| 54 | With 300 groups or fewer, more than half of the escape answer is left | 100 groups 23%, 300 groups 10% | wrong |
| 55 | The own plan is enough: symmetry above 0.3, DNa02 above 0.5, escape below 10% | 0.52 / 0.69; 0.39 / 0.45; 0% / 0% | half |
| 56 | The other brain's plan is enough, same limits | 0.76 / 0.34; 0.30 / 0.40; 0% / 0.3% | half |
| 57 | Symmetry follows the plan, not the cells | female cells 0.76 with the male plan, 0.52 with their own; male cells 0.34 and 0.69 | right |
| 58 | Six senses: extra links and extra error go together (r at least 0.7) | 0.94 / 0.94 | right |
| 59 | Through the body the real brain is level with N2; the eye lags most | 13.3° against 13.1° / 13.0° against 12.9°; eye 4.7° / 3.9° behind | right |
| 60 | Eight fresh runs give the same verdicts and nearly the same bar errors | verdicts yes; 23.2° (first 22.7°), but fixed 37.5° (first 56.9°) | half |
| 61 | The true partner is more alike than a wrong one (by 0.2), in N1–N3 not (below 0.05) | 0.50 / 0.66; copies 0.04 at most | right |
| 62 | The same if glutamate excites (real above 0.1, copies below 0.05) | 0.40; N1 0.00, N2 0.01, N3 0.12 | half |
| 63 | A simpler readout steers the other brain: below 60° and better than 20 with shuffled names | 55.5° and 44.8°; none of 20 as good | right |
| 64 | With sides exchanged it turns away (above 95°); in N6 copies it works (below 65°) | 125° and 123°; 44° and 45° | right |
| 65 | With ten synapses the male motion preference falls below 3% | 4.8% | wrong |
| 66 | N6 gives no motion preference (below 0.5%), N7 less than half | N6 −0.1% / 0.0%; N7 2.6 of 6.2% (male) | right |
| 67 | Silencing LC10 hurts chasing more than 20 random sets | 40.0° against 40.6° intact | wrong |
| 68 | An eye twice as blurred or sharp changes no verdict | 23.4° and 24.5° (N1–N3 at most 17.9°); symmetry 0.56 and 0.46; escape 0% | right |

## 14. Limits, and what one may conclude

**Limits**

* The model is a wiring diagram, not a brain. All neurons have the same speed and the
  same simple response. There are no spikes, hormones or electrical contacts, and
  neurons that use dopamine, serotonin or octopamine have no effect.
* Whether a neuron excites or inhibits is predicted from images, and the effect of
  glutamate is assumed.
* There is one animal per sex, from two laboratories with two methods.
* The body is missing. "Steers worse" means worse with a trained linear readout of the
  outputs, in simple games.
* Cell types were sorted partly by their connections, and the male types were matched to
  the female ones. Part of the success of the building plan, and of the likeness of the
  two brains, is therefore built in.
* Some comparisons rest on two to five copies.
* The copies have not played the fresh episodes with fixed noise yet. We leave open
  whether the real brain beats N4 at the bar game (p = 0.12 with relative noise).

**A reader may conclude** that, in this model,

* the real wiring steers worse because its outputs are far from the eye;
* the list of which cell types connect on which side sets the long routes and the
  untrained abilities, in both brains;
* a few random links improve the trained steering and destroy the mirror symmetry;
* steering depends on few neurons on the routes from the eye to the outputs, and a newly
  trained readout can work around their loss.

**A reader may not conclude** that

* flies steer badly or random brains are better brains: a real fly has fast and slow
  cells and a body, and it learns;
* evolution avoided shortcuts because of the price we measured: we show a cost, not a
  cause;
* the plan is what the genes store: the bits measure our description of the wiring, not
  the genome;
* male brains are more symmetrical or better at seeing motion: this is one animal each;
* a wiring diagram is enough to predict behaviour: motion preference became clear only
  with measured speeds.
