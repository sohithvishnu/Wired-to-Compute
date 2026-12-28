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
