"""The leaky integrate-and-fire brain model of Shiu et al. (2024, Nature 634:210).

    dv/dt = (v0 - v + g) / 20 ms,   dg/dt = -g / 5 ms

A neuron spikes when v passes -45 mV; v and g are then reset and held for
2.2 ms. A spike raises g of every receiver by 0.275 mV per synapse, 1.8 ms
later, negative for inhibitory senders; spikes that arrive while the receiver
is refractory are lost (Brian 2's rule for "unless refractory"). Stimulated neurons get Poisson kicks
large enough to fire them. A silenced neuron sends nothing.

Constants and the order of operations follow the published Brian 2 code
(github.com/philshiu/Drosophila_brain_model, MIT licence), rewritten in numpy
so that the project needs no new package. `experiments/wp4_spiking.py validate`
compares it with the spikes published there.

Neurons that no spike has reached rest exactly at v0, so only the others are
simulated; the set grows as new neurons start to fire.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

DT = 0.1                                 # ms
TAU_M, TAU_G = 20.0, 5.0                 # ms
THRESHOLD = 7.0                          # mV above rest; reset is at rest
REFRACTORY, DELAY = 22, 18               # steps: 2.2 ms and 1.8 ms
W_SYN, KICK = 0.275, 0.275 * 250         # mV


def poisson_trains(stimulated: int, steps: int, trials: int, rate: float, seed: int):
    """Input kicks (steps x stimulated x trials). One seed gives one set of trains,
    so lesions can be compared on identical input."""
    p = rate * DT / 1000
    return np.random.default_rng(seed).random((steps, stimulated, trials)) < p


def simulate(w: sparse.csc_matrix, stimulated, kicks, silenced=()) -> np.ndarray:
    """Spike counts (neurons x trials). `w`[i, j] is signed synapses from j to i."""
    n, (steps, _, trials) = w.shape[0], kicks.shape
    stimulated = np.asarray(stimulated)
    muted = np.zeros(n, bool)
    muted[np.asarray(silenced, int)] = True
    is_input = np.zeros(n, bool)
    is_input[stimulated] = True

    decay_v, decay_g = np.float32(np.exp(-DT / TAU_M)), np.float32(np.exp(-DT / TAU_G))
    push = np.float32(TAU_G / (TAU_G - TAU_M) * (decay_g - decay_v))  # exact effect of g on v

    row = np.full(n, -1)                 # neuron -> row of the simulated set
    members = np.empty(0, int)
    sends = np.zeros(n, bool)            # neurons whose receivers are simulated
    v = np.zeros((0, trials), np.float32)
    g = np.zeros_like(v)
    counts = np.zeros((n, trials), np.int32)

    def include(neurons):
        nonlocal v, g, members
        new = np.unique(neurons[row[neurons] < 0])
        if len(new):
            row[new] = np.arange(len(members), len(members) + len(new))
            members = np.concatenate([members, new])
            grow = np.zeros((len(new), trials), np.float32)
            v, g = np.vstack([v, grow]), np.vstack([g, grow])

    def links(neurons):
        """Positions in w.data of every link sent by `neurons`, and how many each sends."""
        first = w.indptr[neurons]
        count = w.indptr[neurons + 1] - first
        offset = np.repeat(first - np.concatenate([[0], np.cumsum(count)[:-1]]), count)
        return offset + np.arange(count.sum()), count

    include(stimulated)
    empty = (np.empty(0, int), np.empty(0, int))
    waiting = [empty] * DELAY            # spikes on their way, by arrival step
    held = [empty] * (REFRACTORY - 1)    # spikes of the last steps, still refractory

    for t in range(steps):
        # refractory neurons keep v and g while the others move
        who = np.concatenate([h[0] for h in held])
        trial = np.concatenate([h[1] for h in held])
        at = row[who]
        kept_v, kept_g = v[at, trial], g[at, trial]
        v *= decay_v
        v += push * g
        g *= decay_g
        v[at, trial], g[at, trial] = kept_v, kept_g

        over = v > THRESHOLD
        over[at, trial] = False
        r, spike_trial = np.nonzero(over) if over.any() else empty
        spikers = members[r]

        # spikes sent DELAY steps ago arrive
        sender, sender_trial = waiting[t % DELAY]
        if len(sender):
            fresh = np.unique(sender[~sends[sender]])
            if len(fresh):
                include(w.indices[links(fresh)[0]])
                sends[fresh] = True
            position, count = links(sender)
            flat = row[w.indices[position]] * trials + np.repeat(sender_trial, count)
            np.add.at(g.ravel(), flat, w.data[position] * np.float32(W_SYN))
            g[at, trial] = kept_g        # lost on neurons that are refractory
        cell, kicked = np.nonzero(kicks[t])
        v[row[stimulated[cell]], kicked] += np.float32(KICK)

        r = row[spikers]
        v[r, spike_trial] = 0
        g[r, spike_trial] = 0
        counts[spikers, spike_trial] += 1
        loud = ~muted[spikers]
        waiting[t % DELAY] = (spikers[loud], spike_trial[loud])
        rests = ~is_input[spikers]       # stimulated neurons have no refractory period
        held[t % len(held)] = (spikers[rests], spike_trial[rests])
    return counts
