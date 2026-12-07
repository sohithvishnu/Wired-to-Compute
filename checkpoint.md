# Checkpoint talk: Wired to compute?

## 1. The story (about 5 minutes)

**Hook.** "People have plugged the fly connectome into video games. Nobody we found
asked properly whether the fly's wiring matters. We ask: what is in this wiring that
chance would not produce, and does it help?"

**The data.** "FlyWire is a directed, weighted, signed network: 134,181 neurons and
2.7 million links (at least 5 synapses). It is very sparse: about 20 outgoing links
per neuron, 0.015% of all possible pairs."

**The method.** "A number alone means nothing, so we compare with a ladder of random
networks, each keeping more of the real one."

| Model | Keeps |
|---|---|
| N0 | number of neurons and links |
| N1 | each neuron's in- and out-degree |
| N2 | N1 + weights and excitatory/inhibitory identity |
| N3 | N2 + the number of links between each pair of brain regions |
| N4 | the real wiring; only which neurons inhibit is shuffled |

**Finding 1: the wiring is very local and two-way.**

| | Real | N1 | N3 |
|---|---|---|---|
| Reciprocity | 0.140 | 0.003 | 0.035 |
| Average clustering | 0.157 | 0.008 | 0.061 |

"Degrees explain almost none of this. Regions explain part of it, not all."

**Finding 2: hubs exist, but the biggest do not form a club.** "The rich-club ratio
against N1 is about 1.0 up to degree 100 and 0.48 at degree 400. We expected the
opposite. The degree distribution is heavy-tailed but not one clean power law."

**Finding 3: communities are mostly geography.**

| | Modularity | NMI with brain regions |
|---|---|---|
| Real | 0.71 | 0.57 |
| N1 | 0.22 | 0.01 |
| N3 | 0.69 | 0.65 |

"Keep the region-to-region link counts and you get almost the same modularity."

**Finding 4: inhibition is not placed at random (against N4).** "Two excitatory
neurons connect both ways far less than expected (0.27x). An excitatory and an
inhibitory neuron do so more (1.59x). Feed-forward inhibition is only slightly
enriched (1.19x)."

**Punchline.** "The fly brain is local, reciprocal, organised by region, and places
its brakes in a specific way. Next: does that help it do anything?"

**Early hint (say it is preliminary).** "In a first steering test, shuffled networks
passed the bar's position to the output neurons better than the real wiring. One
sample per shuffle, settings not yet explored. We are checking it."

## 2. Where we stand against our hypotheses

| Hypothesis | Status |
|---|---|
| H1 reciprocity, clustering, rich club above chance | First two yes; rich club no |
| H2 heavy-tailed, not a pure power law | Mostly yes; far tail is undecided |
| H3 inhibition not random | Yes; strong for two-way pairs, weak for feed-forward |
| H4 real wiring delivers information better | Early evidence points the other way |
| H5 hub lesions hurt most | Not started |

## 3. What we do next

1. Finish the steering test: wider settings, 20 samples per shuffle, two noise levels.
2. Pong and the memory test.
3. Lesions: remove hubs, bridges, regions and random neurons; measure the damage.
4. Check whether the readout uses the known steering neurons (DNa01, DNa02).
5. Cleanup: 50 null samples; male brain only if time allows.

## 4. Questions to ask the professor

- Is our null-model ladder enough, or would you add a spatial (distance-based) null?
- The steering task can be solved from the eye alone. Is "how well information gets
  through" a good enough question, or do we need a harder task?
- If the real wiring does worse than random, is that a satisfying main result?
- Should we spend the remaining time on lesions or on more tasks?

## 5. Likely questions and short answers

**Why a threshold of 5 synapses?**
To remove likely detection errors; it is the usual choice for FlyWire. We repeated
key measures at 3, 10 and 20 and the conclusions held.

**What exactly is a degree-preserving null model?**
A configuration-model style rewiring: we permute link targets, so every neuron keeps
its in- and out-degree, then repair self-loops and duplicate links.

**Is your rewiring uniform over all such graphs?**
Only approximately. We did not test mixing formally.

**Why not Erdős–Rényi only?**
It has no hubs, so almost anything looks significant against it.

**Your z-scores are in the thousands. Is that meaningful?**
In a network this large the null varies very little, so z is huge for small effects.
We therefore report ratios as the effect size.

**p-values?**
With 20 samples the smallest one-sided empirical p is 1/21 = 0.048 (two-sided 0.095).
We will run 50 or more. We have not yet applied multiple-testing correction.

**Could clustering just come from neurons being close in space?**
Partly. N3 is a coarse spatial control: clustering falls from 19x (N1) to 2.6x (N3).
A distance-dependent null would be the sharper test; we have not done it.

**Did Lin et al. (2024) not report a rich club?**
They did, as a mild effect at moderate degrees. We also see ratios slightly above 1
at degrees 25–50. Our point is that it does not extend to the biggest hubs.
(Reread their definition before the meeting.)

**Is it scale-free?**
We do not claim that. The fitted exponent moves from about 2.1 to 3.0 with the
cutoff; log-normal wins at low cutoffs and the tail cannot separate the two.

**How did you find communities?**
Louvain, Leiden and Infomap. Louvain and Leiden used an undirected version of the
network; Infomap follows direction. NMI with regions was 0.51–0.62.

**Isn't N3 matching regions circular?**
Yes, partly: it keeps the region-to-region counts. The point is that these counts are
enough to give modularity as high as the real one.

**What is structural balance here?**
A triangle is balanced if the product of its three signs is positive. We ignore
direction and drop pairs whose two directions have opposite signs. Real: 55%;
N1–N3: 35–50%; N4: 64%. So the verdict depends on the null.

**How reliable are the signs?**
They are machine predictions of the transmitter. We treat glutamate as inhibitory
and repeated signed measures with it excitatory; conclusions held. Dopamine,
serotonin and octopamine are left unsigned. Photoreceptors are set to inhibitory.

**N1 and N2 give the same reciprocity. Why have both?**
They have the same topology and differ in weights and signs.

**Any weakness in N3?**
About 9% of its links remain the real ones, because small region pairs leave little
room to rewire.

**If you don't know:** "We haven't tested that. It's a good check, and here is how we
would do it."
