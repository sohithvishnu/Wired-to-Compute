# B5 report sections: draft

The sections below moved into the LaTeX report on 28 December and are kept up
to date there. Here only two numbers were corrected, on 29 and 30 December: Pong
against N3, and the bar error of the real network with fixed noise (37.5° over
eight fresh runs; the first run gave 56.9°).

Shivamm. Targets from issue B5: reservoir and tasks (700 words), function
results (1,000), related work (500), abstract (200), conclusion (250).
Section and figure numbers are placeholders until the report is assembled.
Drafted: reservoir and tasks (about 740 words), function results (about
1,070, with every number final as of 16 Dec) and related work (about 465,
references checked). The abstract and the conclusion are still to write.

---

## Reservoir and tasks

**From wiring to dynamics.** We turn the visual-to-motor subnetwork into a
reservoir: a recurrent network with fixed connections and a trained linear
readout. The subnetwork keeps every neuron that the
eye reaches and that can itself reach a descending neuron, which leaves
125,214 neurons and 2,655,167 connections of at least five synapses. A
connection's weight is its synapse count, and its sign comes from the
sending neuron's predicted transmitter: acetylcholine excites, GABA and
glutamate inhibit, and photoreceptors, which release histamine, inhibit too.
Connections from neurons with other transmitters (2.6%) carry no sign and
drop out. We divide each neuron's inputs by their total, so that no neuron is
driven harder just for receiving more synapses, and scale the matrix to a
spectral radius of one. Calling the result Ŵ, activity follows a
leaky rate model,

  x(t+1) = (1 − α) x(t) + α tanh(ρ Ŵ x(t) + g B s(t)),

where s(t) is the screen, B maps it onto the eye, ρ sets the strength of the
recurrent connections, α = 0.3 the speed of the neurons and g = 5 the input
gain. Every neuron has the same time constant and the same nonlinearity, so
any difference between two networks comes from their wiring.

**The eye.** Light enters through the lamina neurons L1, L2 and L3 (4,526 in
the subnetwork). Each takes the viewing direction of the Mi1 column it shares
most synapses with. The positions of the Mi1 neurons are flattened onto a
sheet and spread over each eye's field, front and back swapped by the optic
chiasm. A neuron's input is the screen blurred by a Gaussian of 5° around its
direction, with a negative sign, because light hyperpolarises L1–L3. This flat
approximation is not measured optics, but it gives a retinotopic map
(Figure ?).

**Readout.** The outputs are the 1,256 descending neurons, which carry the
brain's commands to the ventral nerve cord. A linear readout from them gives
the action. We fit it by ridge regression on open-loop episodes, in which the
brain watches the task without controlling it, and the target is always the
ideal action. Gaussian noise (standard deviation 10⁻³) is added to what the
readout sees, so it cannot exploit signals far weaker than the rest. Two baselines bracket the main readout. A readout from
all 125,214 neurons shows whether the information exists anywhere in the
network, and a readout from the eye's own input shows what is possible with
no brain at all.

**Settings are chosen per network.** No single ρ suits every network. At
ρ = 0.95 the activity of the real network's descending neurons is of order
10⁻⁵. For each network we therefore sweep ρ from 0.1 to 3 and pick it, with
the ridge penalty, by closed-loop performance on validation episodes. Each
network is then scored once on test episodes shared by all networks. Each
network is judged at its own best setting.

**Tasks.** Both tasks are closed loops: the readout's action changes what
the eye sees next.

* *Bar fixation.* A vertical bar drifts around the fly with a smooth random
  velocity, and the readout turns the fly by up to 8° per step. The score is
  the bar's mean absolute angle (lower is better). An ideal controller that
  knows the true angle reaches 9.7°; doing nothing gives 85°.
* *Pong.* A ball bounces in a box spanning the front of the visual field, and
  the readout slides a paddle along the bottom. The score is the share of
  balls returned (ideal 0.96, doing nothing 0.21).
* *Pong with a hidden ball.* The same game, but the ball is invisible between
  15% and 55% of the box's height, so it reappears only a few steps before it
  lands. The readout has to carry the ball's position and direction through
  the gap, which makes this a test of memory.

**Comparison.** Every task runs on the real wiring and on 20 networks from
each null model of Section ?: N0 (random links), N1 (the same degrees), N2
(as N1, but each neuron keeps its own sign and synapse counts), N3 (as N2,
within the same pairs of brain regions) and N4 (the real wiring, with the
signs shuffled among neurons). The real brain is a single network, so we
compare it with each family's spread using the Crawford–Howell test for one
case against a small control sample (Crawford and Howell, 1998). We apply
Holm's (1979) correction across the five families and report bootstrap confidence intervals.

---

## Function results

Draft of 16 Dec; Pong and the bar corrected on 29 and 30 Dec.

**The real wiring steers worse at its outputs.** On all three tasks, a
readout from the descending neurons does worse on the real network than on
the degree-preserving nulls (Table ?, Figure ?). In bar fixation the real
network holds the bar at a mean of 37.5° from straight ahead (eight fresh
runs), against
11.1–11.8° for N0–N2 and 27.6° for N3 (eye-only readout 10.0°, doing
nothing 85.4°). In Pong it returns 33% of the balls (mean of eight runs with
fresh games), against 46–47% for N0–N2, 34% for N3 and 48% for the eye alone.
The order is N0 ≈ N1 ≈ N2 > N3 > real > N4 on bar; on both Pong games the
real network is level with N3. The real network is worse than N0–N2 on every
task (Crawford–Howell, Holm-corrected p ≤ 0.014) and worse than N3 on bar.
It beats N4, its own wiring with the signs shuffled, only on Pong (p = 1e-6).

Two controls locate the gap. N2, which gives N1 each neuron's real sign and
synapse counts, scores like N1 everywhere, so the gap is about which neurons
are linked, not about weights or signs. A readout from all 125,214 neurons
removes it: the real network comes within about 1° of every null family on
bar and within 0.05 on Pong. The information needed to steer is in the real
network; it does not reach the descending neurons in a usable form.

**The direction of the gap holds; its size does not.** Changing one setting
at a time on bar fixation (the real network and three samples each of N1
and N3; Table ?), the real wiring is worse in all seven settings. Gain
hardly matters (a gap to N1 of 41–45°). Faster neurons (α = 0.6) bring the
real network to 16.5°, within 1.3° of N3 and 6.3° of N1, and lower or
relative readout noise cuts the gap by about two thirds. Rerunning all three
tasks with relative noise (10% of each neuron's own spread, 10 nulls per
family; Table ?, Figure ?) keeps the order of the families: the real network
is still worse than N0–N2 on bar (22.7° against 10.8–10.9°) and Pong (39%
against 48%; Holm p ≤ 0.022), but hidden-ball Pong no longer separates the
networks (p ≥ 0.09). These gaps may be underestimates: a quarter of the
null readouts chose the weakest ρ tried (4% with absolute noise).

**Why: the outputs are far from the eye, so commands arrive late.**
Counted in links from the L1–L3 inputs, the descending neurons are on
average 3.6 steps away in the real network, against 1.5 in N0 and N1 and
2.9 in N3 (Figure ?a). Degree-preserving rewiring links the eye's many
high-out-degree neurons straight to outputs, a shortcut real flies do not
have. Per step, random wiring loses no more information than real wiring:
at equal distance from the eye, groups of neurons in the real network, N1
and N3 predict the ideal turn about equally well (R² 0.77–0.82 three steps
out; Figure ?c). What distance costs is time. Decoding the ideal turn at
time t from the descending neurons at time t + lag, the real outputs reach
R² 0.97, nearly all of the information, but about 10 steps late; N1 reaches
0.99 after 3 (Figure ?). Ten steps is roughly 3.6 links times the three
steps a neuron needs to respond at α = 0.3. In a closed loop a late command
overshoots, which is why faster neurons close most of the gap.

The real wiring also does something the nulls do not. N4 keeps every real
link but shuffles which neurons inhibit. Along the same paths it loses
information much faster (R² 0.12 four steps out, against 0.58), and it
steers worst of all. Where inhibition sits in the real network helps
signals survive its long paths, in line with the WP1 finding that
inhibition is not placed at random.

**The real wiring holds more memory, but its outputs hold it later.** A
linear readout had to recall a random full-screen flicker 1 to 30 steps
back; the memory capacity is the sum of the held-out R² over these delays
(Jaeger, 2002), with each readout at its own best ρ, swept up to 64 until
every network peaked inside the sweep. Read from all neurons, the real
network holds more than all 50 nulls: 6.50, against 4.29–5.17 for N0–N3
(Holm p ≤ 0.0003) and 5.99 for N4 (best 6.33; p = 0.06; Figure ?), and
relative noise gives the same result (6.49, against 4.60–5.11 and 5.95). The
extra memory therefore comes mostly from where the links run, which N4
shares. It lies at long delays (2.24 for delays 16–30, against 1.93 for N4
and 1.20–1.51 for N0–N3) and needs a strong gain: the real network peaks at
ρ = 12 and N4 at 16–32, against 1–2 for N0–N3. Long, layered paths act as
delay lines. Read from the descending neurons, the real network (4.51) falls
below N0–N2 (5.0–5.1) but stays well above N3 (2.82) and N4 (2.17). Its
outputs recall the last five steps half as well as N0–N2, because the
information has not arrived yet, and inputs 6–15 steps back better than any
null family. With relative noise, N3 and N4 recover at the outputs (4.41 and
3.63, against 4.17), so the real outputs no longer beat N3; the lag and the
deficit to N0–N2 (4.6) remain.

**The hidden ball.** We let each network watch hidden-ball Pong while the
paddle wandered at random, and decoded the ball while it was invisible
(Figure ?). From all neurons, every network recovers its position (R²
0.81–0.87; real 0.84) and part of its speed (0.30–0.42), while the eye
alone gets nothing (−0.03). From the descending neurons, the order of the
closed-loop tasks returns: N0–N2 (0.76–0.81) > N3 (0.57) > real (0.24) > N4
(0.03). Real and random networks alike remember the hidden ball; the real
outputs do not have it yet when it is needed. In closed loop that memory
helps every network about equally (all-neuron readouts 0.37–0.40, against
0.30 for the eye).

**In short.** Under simple, uniform dynamics, the fly's visual-to-motor
wiring is slow to its outputs rather than poor in information. It carries
as much information per step as random wiring, holds more memory and places
its inhibition well, but its long paths deliver commands about ten steps
late. Random wiring steers better only through eye-to-output shortcuts that
a real brain does not have.

## Related work

**Connectomes as reservoirs.** Reservoir computing trains only a linear
readout on top of a fixed recurrent network, as in echo state networks
(Jaeger, 2001) and liquid state machines (Maass et al., 2002). That makes it
a natural way to ask what a wiring diagram can compute without changing its
connections. Suárez et al. (2021) built reservoirs from human connectomes
and trained them on a memory task: they worked best with critical dynamics,
and their performance depended on the network's topology and its modular
organisation. The conn2res toolbox generalises this approach (Suárez et
al., 2024), and Damicelli et al. (2022) found that echo state networks
built from mammalian connectomes perform about as well as classical random
ones. For the fly, Morra and Daley (2022, 2023) imposed the hemibrain's
topology on echo state networks, which matched or beat random reservoirs on
chaotic time series with far less variance. Costi et al. (2025) built a
reservoir from the fly connectome's topology and synaptic weights and found
it overfits less than a random one in time-series prediction, and a recent
preprint reports that connectome-wired reservoirs keep their function better
than random ones when neurons are removed (McAllister et al., 2026). These
studies predict signals open loop and compare the connectome with random
networks of matched size or degrees. We close the loop through a model eye
and the brain's own output neurons, compare against a ladder of five null
models that each keep more of the real structure, and ask where along the
wiring the computation is lost.

**Whole-brain fly models.** FlyWire reconstructed all 139,255 neurons of an
adult fly brain (Dorkenwald et al., 2024), annotated their cell types
(Schlegel et al., 2024) and predicted each neuron's transmitter from
electron micrographs (Eckstein et al., 2024), which gives the signs of our
connections. Lin et al. (2024) described the network's statistics,
including its rich club and motifs. Two models showed that the wiring alone
predicts function. A leaky integrate-and-fire model of the whole brain
reproduced sensorimotor pathways such as those for feeding and grooming
(Shiu et al., 2024), and a connectome-constrained model of the optic lobe,
trained only to estimate motion, predicted neural responses recorded in 26
studies (Lappalainen et al., 2024). Our model is much simpler: every neuron
has the same time constant and nonlinearity, and no connection is trained,
so any difference between networks comes from the wiring.

**Memory and closed-loop tasks.** We measure memory with Jaeger's (2002)
memory capacity, the summed recall of past inputs by a linear readout. Our
first task is a classic of fly vision: a tethered fly turns to keep a
vertical bar in front of it (Reichardt and Wenking, 1969). Pong has become
a test for biological networks since cultured neurons learned to play it in
closed loop (Kagan et al., 2022).

## Abstract and conclusion

Last, once the results are final.

## References for these sections

Checked on 16 Dec against Crossref, the publishers' pages, PubMed or the
authors' own copies. Before submission, check the author list and DOI of
McAllister et al. (2026), a preprint. Reichardt and Wenking (1969) is pages
424–425 on PubMed but page 424 on Springer's own record. Maslov and Sneppen
(2002) is for the null-model section.

* Costi, L., Hadjiivanov, A., Dold, D., Hale, Z. F. and Izzo, D. (2025). The *Drosophila* connectome as a computational reservoir for time-series prediction. *Biomimetics* 10(5), 341. doi:10.3390/biomimetics10050341
* Crawford, J. R. and Howell, D. C. (1998). Comparing an individual's test score against norms derived from small samples. *The Clinical Neuropsychologist* 12(4), 482–486. doi:10.1076/clin.12.4.482.7241
* Damicelli, F., Hilgetag, C. C. and Goulas, A. (2022). Brain connectivity meets reservoir computing. *PLOS Computational Biology* 18(11), e1010639. doi:10.1371/journal.pcbi.1010639
* Dorkenwald, S. et al. (2024). Neuronal wiring diagram of an adult brain. *Nature* 634, 124–138. doi:10.1038/s41586-024-07558-y
* Eckstein, N. et al. (2024). Neurotransmitter classification from electron microscopy images at synaptic sites in *Drosophila melanogaster*. *Cell* 187(10), 2574–2594.e23. doi:10.1016/j.cell.2024.03.016
* Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2), 65–70.
* Jaeger, H. (2001). The "echo state" approach to analysing and training recurrent neural networks. GMD Report 148, German National Research Center for Information Technology.
* Jaeger, H. (2002). Short term memory in echo state networks. GMD Report 152, GMD – Forschungszentrum Informationstechnik.
* Kagan, B. J. et al. (2022). In vitro neurons learn and exhibit sentience when embodied in a simulated game-world. *Neuron* 110(23), 3952–3969.e8. doi:10.1016/j.neuron.2022.09.001
* Lappalainen, J. K. et al. (2024). Connectome-constrained networks predict neural activity across the fly visual system. *Nature* 634, 1132–1140. doi:10.1038/s41586-024-07939-3
* Lin, A. et al. (2024). Network statistics of the whole-brain connectome of *Drosophila*. *Nature* 634, 153–165. doi:10.1038/s41586-024-07968-y
* Maass, W., Natschläger, T. and Markram, H. (2002). Real-time computing without stable states: a new framework for neural computation based on perturbations. *Neural Computation* 14(11), 2531–2560. doi:10.1162/089976602760407955
* Maslov, S. and Sneppen, K. (2002). Specificity and stability in topology of protein networks. *Science* 296(5569), 910–913. doi:10.1126/science.1065103
* McAllister, J., Houghton, C., Wade, J. and O'Donnell, C. (2026). Non-random brain connectome wiring enables robust and efficient neural network function under high sparsity. *bioRxiv* preprint.
* Morra, J. and Daley, M. (2022). Imposing connectome-derived topology on an echo state network. *2022 International Joint Conference on Neural Networks (IJCNN)*, 1–6. doi:10.1109/IJCNN55064.2022.9892629
* Morra, J. and Daley, M. (2023). Using connectome features to constrain echo state networks. *2023 International Joint Conference on Neural Networks (IJCNN)*, 1–8. doi:10.1109/IJCNN54540.2023.10191832
* Reichardt, W. and Wenking, H. (1969). Optical detection and fixation of objects by fixed flying flies. *Naturwissenschaften* 56(8), 424–425. doi:10.1007/BF00593644
* Schlegel, P. et al. (2024). Whole-brain annotation and multi-connectome cell typing of *Drosophila*. *Nature* 634, 139–152. doi:10.1038/s41586-024-07686-5
* Shiu, P. K. et al. (2024). A *Drosophila* computational brain model reveals sensorimotor processing. *Nature* 634, 210–219. doi:10.1038/s41586-024-07763-9
* Suárez, L. E. et al. (2021). Learning function from structure in neuromorphic networks. *Nature Machine Intelligence* 3(9), 771–786. doi:10.1038/s42256-021-00376-1
* Suárez, L. E. et al. (2024). Connectome-based reservoir computing with the conn2res toolbox. *Nature Communications* 15, 656. doi:10.1038/s41467-024-44900-4
