# WP3, WP4 and the follow-up to WP2: predictions written before running

Shivamm, 24 December 2026. This note was written before any of the runs
below. Items marked (P) are already promised in the proposal of 16 November;
the others are new questions raised by the WP2 results. Whatever comes out is
reported, also when it goes against us.

WP2 found that the real wiring steers worse than random wiring when a readout
is trained at the descending neurons, and that it holds more memory. The runs
here ask why, what the real wiring is good for instead, and which neurons it
depends on.

## What the wiring does without any training (RQ4)

Polarity is fixed in advance: flies turn towards a dark vertical bar, light
hyperpolarises L1-L3, so a dark bar drives L1-L3 up. The model is odd, so a
bright bar gives exactly the opposite activity.

1. (P) A dark bar on one side raises DNa02 on that side above its partner on
   the other side. DNa02 drives turns towards its own side.
2. Left and right partners among the descending neurons respond as mirror
   images on the real wiring, and not on N0-N2. N3 lies in between.
3. The fixed rule "turn towards the side whose steering neuron is more
   active" steers better than doing nothing on the real wiring, and better
   than the same rule on the null networks.
4. (P) An expanding dark disc drives the escape neuron DNp01 on its side more
   strongly than it drives most other descending neurons. Removing the
   looming detectors that feed it (LPLC2, and LC4) cuts this response far
   more than removing as many other visual projection neurons.
5. (P) The trained readout puts large turning weights on DNa01 and DNa02,
   with opposite signs left and right.

## Why random wiring steers better (follow-up to H4)

6. Rewiring a small share of the real links at random (3% or less) closes
   most of the steering gap, because it creates shortcuts from the eye to the
   outputs. The error should fall together with the distance from the eye to
   the outputs.
7. The real links are much shorter in space than those of N0-N2, so the
   shortcuts cost wire. N3 lies in between.
8. A null network that keeps degrees and link lengths (issue A2) has outputs
   almost as far from the eye as the real one, and steers almost as badly.

## Fragility (RQ3, H5)

9. (P) Removing hubs breaks the routes from the eye to the outputs, and the
   largest strongly connected part, sooner than removing random neurons.
10. (P) Removing the weakest links first breaks the network sooner than
    removing random links.
11. (P) Silencing hubs or community bridges hurts steering far more than
    silencing as many random neurons.
12. (P) A few network measures predict most of the damage.

## Analysis choices fixed in advance

* Same network, eye, episodes and settings as WP2 (alpha 0.3, gain 5).
* Real network against the null families with the Crawford-Howell test and
  Holm's correction over the families, as in WP2.
* Lesions use the relative-noise setting of WP2, because the real network
  steers well enough there (23 degrees) for damage to show.

---

# Round 2: predictions written before running

Shivamm, 25 December 2026. Round 1 has run (its results are known when this
is written); nothing below has. Round 1 in one line: rewiring 3% of the links
repairs the steering, hubs are the weak points, and untrained activity shows
left-right mirror symmetry and an escape route that random wiring lacks.

A preprint of 10 November 2026 (Liu, arXiv 2611.14508) shows that "real wiring
beats random wiring" can flip with model settings nobody has measured, and
asks for verdicts as a share of plausible settings. Item 19 does that.

## A second brain (P)

The male brain (male CNS v1.0, Janelia and Google, 2026): another animal, the
other sex, another microscope, another team. Same code, same settings, brain
only. FlyWire's rule (a link is at least 5 synapses) is kept; 10 synapses is
the check, because the male reconstruction finds about twice as many synapses.

13. Structure: reciprocity and clustering are at least ten times those of N1;
    the biggest hubs form no rich club; two-way pairs of an excitatory and an
    inhibitory neuron are more common than in N4, excitatory-excitatory ones
    rarer.
14. Trained bar steering at the descending neurons: the real wiring is worse
    than N1, N2 and N3, and its outputs lie further from the eye.
15. Untrained: mirror symmetry of left and right partners, DNa02 more active on
    the bar's side, and the looming response of DNp01 gone without LPLC2 and
    LC4, all as in the female.
16. Rewiring 3% of the links closes most of the steering gap, and silencing
    hubs hurts more than silencing random neurons.

## Two more tests of the untrained wiring against known biology

17. Escape direction. Real flies (Dombrovski et al. 2023, Nature 613:534): DNp02
    answers more to objects looming from the front, DNp11 to those from behind,
    DNp01 and DNp04 show no preference. Prediction: over discs at 10-150 degrees
    on a neuron's own side, the front-minus-rear index is larger for DNp02 than
    for DNp11, with DNp01 and DNp04 in between. Null networks show no such order.
18. Motion detectors. Real T4 and T5 cells come in four kinds (Maisak et al.
    2013, Nature 500:212): a prefers front-to-back motion, b back-to-front, c
    upward, d downward. Prediction: with moving stripes, each of the eight types
    responds most strongly to its known direction (2 of 8 expected by chance).
    I am unsure about this one: real motion detection also needs fast and slow
    cells, and all our model neurons are equally fast.

## Does the verdict depend on unmeasured settings?

19. For 60 random settings (recurrent strength, neuron speed, input gain,
    readout noise, drawn over wide ranges), count in which share the real
    wiring beats N1, N2, N3 and N4. Prediction: worse than N1 at trained
    steering in at least 90% of settings; better than N1 at mirror symmetry and
    at the escape route in at least 90%.

## Nature or nurture: how much training does each wiring need?

20. Train the bar readout on 5 to 1,700 examples. With no training the real
    wiring already does better than random wiring (round 1). Prediction: random
    wiring overtakes it within a few dozen examples, so the curves cross. A
    readout that starts from the innate rule (turn towards the side where DNa02
    is more active) and only learns corrections helps the real wiring at small
    numbers of examples and helps random wiring not at all.

## Why the brain has so few shortcuts

21. N5, a new null model (issue A2), keeps every neuron's degrees, weights and
    signs and also the lengths of the links. Prediction (item 8 above): its
    outputs lie almost as far from the eye as the real ones and it steers
    almost as badly. If so, short wires are the reason.
22. The price of shortcuts: the same few per cent of rewired links that repair
    steering also remove at least half of the real wiring's lead in memory.

## Fragility

23. Silencing 1% of the neurons picked by degree or flow hurts more than each
    of 20 random sets of the same size.
24. Whole cell types silenced in the model, against known experiments: flies
    without working T4 and T5 cells lose their response to moving stripes but
    still turn towards a bar, less well (Bahl et al. 2013, Nature Neuroscience
    16:730). Our estimates of round 1 rank T4 and T5 types among the most
    important for the bar, so the model may disagree with the fly here.

## Specialist or general-purpose (H6, P)

25. Two fly tasks with a trained readout: chasing a small target, and holding
    still while stripes rotate around the fly (optomotor). H6 says the real
    wiring compares better with random wiring here than on the bar and Pong.

## Analysis choices fixed in advance

* Same tests as before: Crawford-Howell against each null family, Holm over the
  families; rank tests over all null networks where a direction was predicted.
* New random networks use the same seeds in both brains.
* Items 17, 18: recurrent strength 1 as in round 1, with 0.5 and 2 as checks.
* Every result is reported, also when it goes against us.

---

# Round 3: predictions written before running

Shivamm, 25 December 2026, 21:00. Known when this is written: round 1, the
real networks of round 2, and the structure of N5 (its wires are as short as
the real ones, yet its outputs lie only 2.3 steps from the eye, against 3.6 in
the real brain; so item 21 already looks wrong). The random networks of round
2 are still running. Nothing below has run.

## How much detail does each ability need? A ladder of null models

Short wires do not explain the long routes, so something else in the wiring
does. Genes cannot name single neurons; they can say which *types* of neuron
connect. Two new null models keep that blueprint:

* N6: N2, but every link may only move to a receiver of the same cell type on
  the same side. Which types connect, how strongly, and on which side stays;
  which individual cells connect is random.
* N7: N6, and every neuron also keeps its number of links at every distance.

All families run through the same list of properties, so that a table can show
which level of detail brings each one back.

26. N6 brings back the long routes (within 0.2 steps of the real 3.61), at
    least half of the left-right mirror symmetry, the dedicated escape route
    (under 10% left without LPLC2 and LC4) and DNa02 following the bar (above
    0.5). It does not bring back what depends on the map of the visual field:
    the front-to-rear gradient of the LC4 cells and the directions of T4 and T5.
27. N7 brings back these maps too, to at least 80% of the real value.
28. Trained steering: N6 is as bad as the real network or worse, because it has
    the long routes and has lost the map.

## Textbook network science on the same data

29. Percolation theory: when neurons are removed at random, the largest
    strongly connected part of N1 follows the formula for random graphs with a
    given degree sequence to within 2 percentage points. The real network falls
    below it, because its links are clustered.
30. Controllability (Liu, Slotine and Barabasi 2011): the share of neurons that
    must be driven to control the whole network is set by the degrees, so the
    real network and N1 differ by less than a tenth, and both need far more
    than N0.
31. Other senses: the eye is the sense farthest from the outputs, and the
    excess of the real over the random distance is largest for the eye.

## How sure are the results?

32. Losing 20% of all synapses at random (a pessimistic guess at the errors of
    the reconstruction) changes no verdict on the untrained wiring: mirror
    symmetry above 0.4, DNa02 above 0.6, escape response without LPLC2 and LC4
    below 5%.
33. Male flies chase females, with circuits that differ between the sexes.
    Prediction, with little confidence: compared with their own random
    networks, the male wiring does better at chasing than the female wiring.

# Round 4: can a second injury repair the first? Predictions written before running

Shivamm, 25 December 2026, 21:39. Known when this is written: the whole-type
lesions of item 24. Silencing all T4 cells gives an error of 86 degrees, all T5
cells 76, but both together only 35. LC4 alone gives 64, LPLC2 alone 43, both
35. So two injuries can hurt less than one. Network science calls this a
synthetic rescue (Motter 2010); in the brain it is known as the Sprague effect
(Sprague 1966: a cat that is blind on one side after a cortical lesion orients
again after a second lesion in the opposite midbrain). `wp3_rescue.py` tests
how common it is and whether it can be foreseen.

34. Pairs: all pairs of the 16 cell types whose silencing hurts most. At least
    one pair in ten is a rescue: both silenced together steer at least 5
    degrees better than the better one of the two alone.
35. Rescues can be foreseen without the game. Replay the same picture to the
    brain, note how the turn command changes when A or B is silenced, and add
    the two changes. The size of the sum predicts the error of the pair (rank
    correlation above 0.5), because rescues are pairs that push the command in
    opposite directions.
36. One side: silencing a type on one side only makes the fly circle (a mean
    turn far from zero, of opposite sign for left and right). For at least half
    of the types, silencing the other side as well lowers the error, although
    twice as many neurons are then lost.

## What a wiring diagram leaves out: the speed of the cells

Added 25 December 2026, 21:50. Known: with the same speed for every neuron, the
real wiring gives the motion detectors T4 and T5 only a 0.5% preference for
their known direction (rho 1; more than any random network, but tiny).

Real motion detection compares a fast signal with a slow one from the
neighbouring point. Arenz et al. (2017, Curr. Biol. 27:929) measured the input
cells: Mi1, Tm3, Tm1, Tm2 and Tm4 are fast (time constants of 100-270 ms), Mi4,
Mi9 and Tm9 slow (about 500 ms for Tm9). `wp4_speeds.py` gives these eight types
their speeds and changes nothing else. "Slow" is 2, 3 (headline) or 5 times
slower than all other neurons; the measured ratio is 2 to 5.

37. With the measured speeds all eight detector types of the real wiring prefer
    their known direction over the opposite one, and the mean preference at
    rho 1 grows at least threefold. Random wiring (N1-N3) stays around zero.
38. Control: with the speeds swapped (the fast cells slow and the slow cells
    fast) the preference of the real wiring turns round, so its mean is
    negative.

## Why is steering so fragile? A tug of war

Added 25 December 2026, 21:55. Known: in the open-loop replay, many of the 16
harmful types change the turn command in opposite directions, and losing T5c
alone changes it by 3 units although the command only runs from -1 to 1.
Nothing is known yet about random networks.

39. The command of the real network is a small difference between large opposing
    pulls. Pull ratio of the outputs (sum of the sizes of all contributions,
    divided by the size of their sum) and of the inner cell types (largest
    change after losing one type, relative to the command) are at least twice
    as large in the real network as in N1. This is why losing a few neurons
    can ruin steering, and why losing an opponent can repair it.

# Round 5: three gaps closed before the report. Predictions written before running

Shivamm, 28 December 2026, 21:26. Known when this is written: rounds 1-4 as far
as they ran on 25 December, and, for the real networks only, the first numbers
of `wp4_speeds.py` (female) and `wp4_biology.py` (male). `wp4_innate.py` had just
finished on the real male network, but its numbers had not been looked at.
Nothing below has run.

## Is it really the distance? (follow-up to item 6)

Rewiring 3% of the links repairs steering, but it changes more than distances.
A new null model tests the distance alone:

* N8: N2, but every link may only move to a receiver that is as many steps from
  the eye as the old one. Every shortest route from the eye keeps its length;
  everything else about the wiring is random.

40. N8 steers badly although only the distances are left: at least 40 degrees
    with fixed noise (real 57, N2 11), at least 18 with relative noise (real 23,
    N2 11).
41. Rewiring 3% of the links inside the layers does not repair the real wiring:
    the error stays above 40 degrees (fixed noise), against 17 after free
    rewiring of 3%.
42. N8 has lost the abilities that need no training: mirror symmetry below 0.15,
    escape response without LPLC2 and LC4 above 50%.

## How little brain is enough? (counterpart of the lesions)

The lesions ask which neurons are necessary. `wp3_minimal.py` asks which are
sufficient: all inner neurons are silenced except a few, the readout is trained
again, and the fly steers.

43. The 3% of inner neurons with the largest flow from eye to outputs, together
    with the eye and the outputs, steer within 5 degrees of the whole brain.
    3% random neurons do not (error above 60 degrees).
44. The 3% with the most links do worse than the 3% with the most flow.

## One readout, two brains (WP4, replication)

`wp4_transplant.py` trains the readout on one brain and uses it, unchanged, in
the other. The two brains share 430 types of descending neurons with a left and
a right member; the readout sees the mean activity of every type on each side.
Each brain only scales its own activity, for which no answers are needed.

45. The readout trained on the female brain steers the male brain better than
    doing nothing (below 60 degrees, against 85), and the other way round.
46. With the names of the types shuffled, or on N1 copies, it does not (above 75
    degrees). With left and right exchanged it turns away from the bar (above
    95 degrees).
47. The 430 types answer a standing bar alike in both brains: median correlation
    of their tuning curves above 0.5, against about 0 with shuffled names.

## Does the Pong result hold in fresh games? (29 December, before the run)

On Sohith's computer rounding alone moved the real brain's share of returned
balls from 0.27 to 0.31: at the coupling it chose for Pong (rho 2) small
differences grow. In the first run the real brain was worse than N3 (Holm
p = 0.03). At 0.31 it would not be (p = 0.26 before correction).

`wp2_pong_repeat.py` trains and tests the real network eight times and every N3
and N4 copy four times, with new noise and new games. The first run is not used.

48. The real brain still returns fewer balls than N3 and more than N4 (Holm
    p below 0.05 for both). If one of the two fails, the report drops that claim.

# Round 6: what is written in the wiring? Predictions written before running

Shivamm, 29 December 2026, 17:20. Known when this is written: all results of
rounds 1-5. Two of them raise the question of this round. The cell types and
sides alone (N6) bring back the long routes, the poor trained steering and the
abilities that need no training, in both brains. And 3% of the links rewired at
random repair the trained steering. So the wiring looks less like a computer and
more like a building plan, and the plan has a price.

New research question (RQ5): what in the wiring carries the innate abilities, how
short can its description be, and what would the brain lose with shortcuts?

## What do shortcuts cost? (`wp4_price.py`)

The rewired networks of `wp2_shortcuts.py` (same shares, same seeds) take the
tests that need no training.

49. Mirror symmetry falls faster than the links are rewired: with 3% of the links
    rewired less than half of it is left (below 0.25, real 0.51).
50. The escape line is short (LPLC2 and LC4 feed DNp01 directly), so it lasts
    longer: with 3% rewired less than 20% of the response is left without these
    cells (real 0%, N2 about 100%).
51. No share gives both: wherever at least half of the steering gap (fixed noise)
    is closed, at least a fifth of the mirror symmetry is gone.

## How much plan does an ability need? (`wp4_plan.py levels`)

N6 sorts the neurons into about 17,000 groups (cell type and side). Here the plan
gets coarser: sides only, super class and side, or cell types merged by the
likeness of their wiring into 30, 100, 300, 1,000 and 3,000 groups on each side.
Within the plan the links are shuffled as in N6.

52. The long routes and the poor trained steering need little: at least 80% of
    both is back with 100 groups.
53. Mirror symmetry needs even less: more than half of it is back with sides and
    super classes.
54. The escape line needs the most: with 300 groups or fewer, more than half of
    the response is left without LPLC2 and LC4.

## A brain built from the other brain's plan (`wp4_plan.py transfer`)

The plan is a table: how many links go from every type on every side to every
other. A new brain is drawn from this table alone (no neuron keeps its own number
of links), once from the brain's own plan and once from the other brain's plan.
Only types that both brains have take part (94-95% of the neurons).

55. The own plan is enough: mirror symmetry above 0.3, DNa02 above 0.5, less than
    10% of the escape response left without LPLC2 and LC4, in both brains.
56. The other brain's plan is enough too, by the same three limits.
57. Mirror symmetry follows the plan and not the cells: the male plan gives more of
    it than the female plan, in both brains (real male 0.68, female 0.51).

## Is it a law of distance? The same task through six senses (`wp2_senses.py`)

A source moves around the fly. One side of a sense feels more of it, the other
side less, and the readout has to turn the fly towards it. Task, stimulus and
readout are the same for every sense (sight, smell, taste, touch and hearing,
warmth, body); only the entry differs. Noise is relative to every neuron's own
spread. Known: the steps from every sense to the outputs (`wp3_senses.csv`).

58. The more extra steps a sense has in the real brain (real minus N2), the more
    its steering lags behind N2: rank correlation of at least 0.7 over the senses.
59. Through the neurons that come up from the body (1.2 steps) the real brain
    steers as well as N2, to within 3 degrees; through the eye the lag is largest.

## Do the other scores of the real brain hold? (`wp2_pong_repeat.py others`)

Like Pong before, the other scores of the real network rest on one run each.

60. Eight fresh runs give the same verdicts: on the bar the mean stays within 5
    degrees (fixed noise) and 2 degrees (relative noise) of the first run; at
    hidden Pong with fixed noise and at Pong with relative noise the real brain
    stays below N0-N2 (Holm p below 0.05).

## Is mirror symmetry more than a common up and down? (`wp4_mirror.py`)

If all outputs rise and fall together, every left neuron looks like a mirror
image of every right one. So the true partner is compared with wrong partners.

61. In the real brain the true partner is more alike than a wrong one (median r at
    least 0.2 higher), and in N1-N3 it is not (below 0.05).
62. With glutamate counted as excitatory, the symmetry of N1-N3 is only a common up
    and down (own minus wrong below 0.05), that of the real brain is more (above
    0.1).

## One readout, two brains: second attempt (`wp4_transplant.py second`)

The first attempt failed. The exploration suggested why: the readout was tuned too
finely to its own brain. Now it is chosen, on the donor alone, by how well it still
steers after moving to the other half of the donor's own brain. New noise and new
episodes; shuffled names, exchanged sides and N1 receivers as controls; N6
receivers are new.

63. It steers the other brain better than all 20 readouts with shuffled names and
    better than 60 degrees, in both directions.
64. With left and right exchanged it turns away (above 95 degrees), and it still
    works in N6 copies of the receiving brain (below 65 degrees).

## Why do the male motion detectors do better? (`wp4_speeds.py`)

A T4 cell has 15 links in the male data and 8 in the female, because the newer
data set found more synapses. At ten synapses per link the male has 5.

65. At ten synapses per link the preference of the male detectors falls from 6%
    to below 3%, about the female level.
66. The blueprint alone (N6) gives no preference (below 0.5%), and N7 less than half
    of the real one.

## Which neurons do the tasks rely on? (promised in the proposal)

67. Silencing the LC10 cells hurts chasing more than silencing as many random
    visual projection neurons (more than all 20 draws). Little confidence: the
    readout may use other routes.

## Settings and copies promised in the proposal

68. An eye twice as blurred or twice as sharp changes no verdict: the real brain
    steers worse than N1-N3 at both noise levels, keeps mirror symmetry above 0.3
    (N1-N3 below 0.15) and its escape line (below 5% left).

No prediction: ten instead of three copies of N1 and N2 for the male brain.

# Round 7: the same episodes for everyone. Predictions written before running

Shivamm, 30 December 2026. Known when this is written: all results of rounds 1-6.
In fresh episodes the real brain's bar error with fixed noise fell from 57 to 37
degrees, so the first test episodes were hard for it, and probably for other
networks with long routes. All other networks have only played those first
episodes. This round removes the difference.

`wp2_pong_repeat.py fair`: five copies each of N0-N8 (ten of N4) and of the real
wiring with 0.3, 1 and 3% of its links rewired play the first four of the fresh sets
that the real brain has played, with fixed and with relative noise. Same training
data, same noise and same test episodes for all; the coupling stays as chosen in the
first run. A network's score is its mean over the four sets. 520 runs, the ones with
fixed noise first.

69. Fixed noise: the real brain stays worse than N0-N3 (Holm p below 0.05). The
    copies with its building plan (N6, N7) fall by at least 8 degrees against their
    first run and end within 8 degrees of the real brain.
70. Relative noise: no family mean moves by more than 2 degrees against its first run.
    The real brain stays worse than N0-N3 and N5 (Holm p below 0.05) and does not
    differ from N6, N7 and N8.
71. Rewired links: at both noise levels the error falls from 0.3 to 1 to 3%, and at 3%
    it lies below 20 degrees (fixed) and below 14 degrees (relative).
72. N4, the real links with shuffled signs: with fixed noise the real brain is better
    (Holm p below 0.05). With relative noise we do not know (first p = 0.12). Only a
    Holm p below 0.05 counts; otherwise the report says that the real signs make no
    clear difference for trained steering.
