# C4, spiking-model check: predictions written before running

28 December 2026. Known when this is written: our numpy version of the Shiu
model reproduces five published runs, and the WP3 damage results. No lesion
except three published single-neuron ones has been looked at.

Question (proposal, RQ4): do the network measures that predict damage in our
steering model also find the neurons that matter in a published spiking model
of another behaviour, feeding?

Setup, fixed in advance:

* Model of Shiu et al. (2024), whole brain, FlyWire 783, their weights and signs.
  The 20 sugar neurons of their example that exist in 783 get 100 Hz input.
  The readout is the firing rate of MN9 (720575940660219265), which extends the
  proboscis. 30 trials of 1 s; every lesion gets the same input trains.
* Network measures from `src/damage.py`, as in WP3, on our 5-synapse network,
  with the sugar neurons as sources and MN9 as target.
* Sugar neurons and motor neurons are never silenced.
* Single lesions: every neuron that fires in the intact run. Silencing a
  neuron that never fires cannot change this model, so its effect is exactly 0.
* A neuron is *critical* if silencing it lowers MN9 by at least 10%.
* Score of a measure: the chance that it ranks a critical neuron above another
  one (AUC, 0.5 = guessing). The same score is computed on the WP3 effects,
  calling as many top neurons critical.
* Group lesions: the top 0.1, 0.3, 1 and 3% by each measure, against 20 random
  sets of the same size.

Predictions:

1. Flow is the best single measure here too.
2. Plain hub measures (degree, PageRank, betweenness) do worse than flow.
3. Silencing 1% at random leaves MN9 within 10%; the top 1% by degree at least
   halves it.
4. The order of the 13 measures agrees between the two models (rank
   correlation above 0.5).

# Results (28 December 2026)

**The model is a faithful copy.** Five published runs: correlation of firing
rates at least 0.9996, MN9 within 2 Hz (`results/wp4_spiking_validation.csv`).

**Few single neurons matter.** The intact run fires 410 neurons and MN9 at
61.1 Hz. Of the 357 we silenced one at a time, 7 are critical; the worst, a
CB0553 neuron, costs MN9 33%. Four raise MN9 by 10% or more, DNge031 by 50%.

| Measure | feeding, all neurons | feeding, only neurons that fire | steering (WP3) |
|---|---|---|---|
| flow | 1.00 | 0.95 | 0.99 |
| steps from the source | 1.00 | 0.73 | 0.43 |
| steps to the output | 0.99 | 0.78 | 0.94 |
| strength | 0.98 | 0.69 | 0.97 |
| PageRank | 0.96 | 0.63 | 0.95 |
| degree | 0.96 | 0.61 | 0.95 |
| betweenness | 0.82 | 0.46 | 0.99 |

(AUC, 0.5 = guessing. All 13 measures: `results/wp4_spiking_measures.csv`.)

Change of MN9 after silencing groups:

| Picked by | 0.1% (134) | 0.3% | 1% | 3% |
|---|---|---|---|---|
| flow | -100% | -100% | -100% | -100% |
| degree | 0% | 0% | +6% | -96% |
| betweenness | 0% | +4% | -1% | +37% |
| PageRank | +4% | +2% | -98% | -100% |
| random, mean of 20 | 0% | +1% | +2% | -1% |
| random, range | 0 to +1% | 0 to +8% | -25 to +30% | -34 to +56% |

The predictions:

1. **Held.** Flow is the best measure in both models.
2. **Held.** Every hub measure does worse, most clearly among firing neurons.
3. **Half failed.** Random 1% changes MN9 by 2% on average, but single draws by
   up to 30%. The top 1% by degree does not halve MN9; it takes 3%.
4. **Failed.** The order of the measures does not agree (rank correlation 0.19,
   p = 0.54). Betweenness is near the top for steering and poor for feeding.

So: what carries over is flow, which knows where the signal enters and leaves.
Being a hub of the whole brain does not say much about one behaviour.

Checks: with new input trains the seven critical neurons lose 9-37% (one falls
just below the 10% line). With cutoffs of 5% or 10%, for drops or for changes
either way, flow has an AUC of at least 0.98 (0.83-0.95 among firing neurons)
and the order of the measures never agrees significantly (0.18-0.38).

Limits: only 7 critical neurons; one behaviour, one input strength. High AUCs
over all neurons partly say "this neuron is near the circuit", hence the column
for firing neurons. Among them no measure predicts the signed size of the
effect (rank correlations within 0.13 of zero).
