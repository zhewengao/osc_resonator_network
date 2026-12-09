# Solving Sudoku with resonator networks and coupled oscillators

This page shows how a resonator network [[1]](#references), [[2]](#references) solves 9×9 Sudoku puzzles. Every row, column, and block of a puzzle poses a factorization problem in which the blank cells are the unknown factors, and the resonator network solves these problems jointly by searching in superposition. Part 1 presents the resonator network as a discrete-time algorithm on hypervectors, and Part 2 its implementation with coupled phase oscillators [[3]](#references), which evolve in parallel and in continuous time. Part 3 shows Killer Sudoku, where support-based deduction runs first and the resonator network continues when deduction stalls.

## Part 1: the resonator network

### Fourier holographic reduced representations

Numbers are represented by *hypervectors*, random high-dimensional vectors: two randomly drawn hypervectors are nearly orthogonal with high probability, with a similarity that fluctuates around zero with a standard deviation of order $1/\sqrt{D}$, where $D$ is the dimension. In Fourier holographic reduced representations (FHRR) [[4]](#references), a hypervector $\mathbf{a} \in \mathbb{C}^D$ has components of unit magnitude, $a_\ell = e^{\mathrm{i}\theta_\ell}$ for $\ell = 1, \dots, D$, where $\theta_\ell \in [0, 2\pi)$ is the phase of the $\ell$-th component. In vector form, $\mathbf{a} = e^{\mathrm{i}\boldsymbol{\theta}}$, with the exponential applied component-wise. The phases of a random hypervector are drawn independently and uniformly from $[0, 2\pi)$.

*Binding*, denoted by $\odot$, is the component-wise product, so that the phases add, and $\bigodot_{m=1}^{M} \mathbf{a}_m = \mathbf{a}_1 \odot \cdots \odot \mathbf{a}_M$ denotes a sequence of bindings. *Unbinding* is binding with the component-wise complex conjugate $\overline{\mathbf{b}}$, which subtracts the phases of $\mathbf{b}$; since $\mathbf{b} \odot \overline{\mathbf{b}} = \mathbf{1}$, it removes $\mathbf{b}$ from the bound hypervector. *Superposition* adds hypervectors component-wise. The components of the result no longer have unit magnitude; the magnitude normalization

```math
\mathrm{norm}(\mathbf{z})_\ell = \frac{z_\ell}{|z_\ell|}, \qquad \ell = 1, \dots, D,
```

keeps the phase of every component $z_\ell$ of a vector $\mathbf{z} \in \mathbb{C}^D$ and sets its magnitude to one. The inner product of $\mathbf{a}, \mathbf{b} \in \mathbb{C}^D$ is $\langle \mathbf{a}, \mathbf{b} \rangle = \mathbf{a}^{\top}\mathbf{b} = \sum_{\ell=1}^{D} \overline{a_\ell} b_\ell$, where $\top$ denotes the conjugate transpose, and the L2 norm is $\lVert \mathbf{a} \rVert = \sqrt{\langle \mathbf{a}, \mathbf{a} \rangle}$. The *complex similarity* of $\mathbf{a}$ and $\mathbf{b}$ is

```math
\delta(\mathbf{a}, \mathbf{b}) = \frac{\langle \mathbf{a}, \mathbf{b} \rangle}{\lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert},
```

a complex number with $|\delta(\mathbf{a}, \mathbf{b})| \le 1$; for two FHRR hypervectors, $\delta(\mathbf{a}, \mathbf{b}) = \langle \mathbf{a}, \mathbf{b} \rangle / D$. The resonator network uses the cosine similarity $\cos(\mathbf{a}, \mathbf{b}) = \mathrm{Re}(\delta(\mathbf{a}, \mathbf{b}))$, and the coupled oscillators use the magnitude $|\delta(\mathbf{a}, \mathbf{b})|$.

### Resonator network dynamics

For an $n \times n$ puzzle, each of the $n$ rows, $n$ columns, and $n$ blocks is referred to as a *constraint*, so that there are $3n$ constraints in total, each denoted by $u$. The three constraints of cell $c$ are denoted by $\mathcal{U}_c$, and the blank cells of constraint $u$ by $\mathcal{B}_u$.

**Codebook.** Each number $d \in \lbrace 1, \dots, n \rbrace$ is assigned a random FHRR hypervector $\mathbf{v}(d) = e^{\mathrm{i}\boldsymbol{\theta}(d)} \in \mathbb{C}^D$, where $\boldsymbol{\theta}(d) \in [0, 2\pi)^D$ are its phases. The codebook contains the set $\lbrace \mathbf{v}(1), \dots, \mathbf{v}(n) \rbrace$.

**Target vectors.** For each constraint $u$, the set of numbers that do not appear among its givens is denoted by $\mathcal{M}_u$ (the *missing* numbers of $u$). The target vector of $u$ is the binding of the hypervectors of its missing numbers,

```math
\mathbf{t}_u = \bigodot_{d \in \mathcal{M}_u} \mathbf{v}(d),
```

and is set to $\mathbf{1}$ if $u$ contains no blank cells. In a solved puzzle, the binding of the hypervectors placed in the blank cells of $u$ equals $\mathbf{t}_u$ in any order, since binding is commutative. Each constraint therefore poses a factorization problem in which the blank cells are the unknown factors.

**Candidate sets.** A number should be placed in blank cell $c$ only if it is missing from all three constraints of $c$. The *candidate set* of $c$ is therefore

```math
\mathcal{C}_c = \bigcap_{u \in \mathcal{U}_c} \mathcal{M}_u .
```

**Initialization.** The estimate of cell $c$ is an FHRR hypervector $\hat{\mathbf{x}}_c$. For a given cell, it is the hypervector of its number and is kept fixed. For a blank cell, it is initialized with random phases.

**Resonator network update.** One iteration of the resonator network updates every blank cell $c$ once, in four steps.

*1) Residual.* For each constraint of $c$, the estimates of the other blank cells of the constraint are unbound from its target vector, and the three results are superimposed:

```math
\mathbf{r}_c = \sum_{u \in \mathcal{U}_c} \mathbf{t}_u \odot \overline{\bigodot_{q \in \mathcal{B}_u \setminus \lbrace c \rbrace} \hat{\mathbf{x}}_q} .
```

The residual $\mathbf{r}_c$ contains the information about $c$ that is left once the current estimates of the other blank cells have been accounted for.

*2) Similarity.* For every candidate number $d \in \mathcal{C}_c$, the cosine similarity between its hypervector and the residual is computed, $s_c(d) = \cos(\mathbf{v}(d), \mathbf{r}_c) = \mathrm{Re}(\delta(\mathbf{v}(d), \mathbf{r}_c))$.

*3) Masked softmax.* The similarities are converted into probabilities over the candidate set,

```math
p_c(d) =
\begin{cases}
  \dfrac{\exp\big(\beta\, s_c(d)\big)}{\sum_{d' \in \mathcal{C}_c} \exp\big(\beta\, s_c(d')\big)}, & d \in \mathcal{C}_c, \\[8pt]
  0, & d \notin \mathcal{C}_c,
\end{cases}
```

where $\beta \gt 0$ is the inverse temperature: the larger $\beta$, the more the probability is concentrated on the most similar candidate hypervector.

*4) Clean-up.* The estimate is replaced by the phase-normalized superposition of the candidate hypervectors, weighted by their probabilities,

```math
\hat{\mathbf{x}}_c \leftarrow \mathrm{norm}\Big( \sum_{d \in \mathcal{C}_c} p_c(d)\, \mathbf{v}(d) \Big).
```

This step is referred to as the *softmax clean-up*. In a *linear clean-up*, the probabilities are replaced by the inner products of the candidate hypervectors with the residual, $`\hat{\mathbf{x}}_c \leftarrow \mathrm{norm}\big( \sum_{d \in \mathcal{C}_c} \langle \mathbf{v}(d), \mathbf{r}_c \rangle \mathbf{v}(d) \big)`$, and each blank cell is read out as the candidate with the largest $|\delta(\mathbf{v}(d), \mathbf{r}_c)|$ instead of the most probable one.

Updates are performed either *synchronously*, in which case all blank cells are updated from the estimates of the previous iteration, or *asynchronously*, in which case the blank cells are updated one at a time, in a random order in every iteration, each using the most recent estimates of the other cells. The animations below use asynchronous updates and the softmax clean-up.

**Readout and stopping criterion.** After each iteration, every blank cell is assigned its most probable number, $\hat{d}_c = \arg\max_d p_c(d)$. The resonator network stops as soon as the resulting grid is valid, or after 50 iterations.

**Restarts and confidence-guided filling.** The outcome of a run depends on its random initial estimates and, with asynchronous updates, also on the random update order. *Restarts* therefore start a new attempt from new random initial estimates and, with asynchronous updates, a new update order whenever an attempt has not found a valid grid within 50 iterations, up to 50 attempts (2500 iterations) in total. *Confidence-guided filling* uses the stability of the estimates: a blank cell is considered stable when its most probable number has remained the same for two consecutive iterations. After each iteration, the stable blank cell with the highest probability is filled with its most probable number and treated as a given thereafter. Since a filled cell is never revisited, confidence-guided filling can lead to a contradiction, in which a blank cell is left with no candidate. In such cases, the attempt ends unsolved and, with restarts, is followed by a new attempt in which the cells filled by confidence-guided filling are blank again.

### Restarts

<p align="center">
  <img src="assets/resonator_restart_s07_seed36.gif" width="506" alt="Resonator network with restarts">
</p>

This puzzle has sparsity 0.7: 57 of the 81 cells are blank. The codebook has dimension $D$ = 10,000, and $\beta = 2$.

**How to read it.** Each frame is the grid after one iteration. Givens are black on gray. Each blank cell shows its most probable number:
- blue if no other cell in its row, column, or block has the same number;
- red if one does;
- faded if the network is still uncertain.

The plot below the grid counts the blank cells in conflict over all iterations.

**What happens.** An attempt can settle in a state with a few conflicts that it never leaves. After 50 iterations without a valid grid, the network **restarts** from new random initial estimates and a new update order, with the same codebook. Here attempts 1–4 get stuck. Attempt 5 solves the puzzle at its iteration 25, after 225 iterations in total.

### Confidence-guided filling

<p align="center">
  <img src="assets/resonator_cf_s07_seed445.gif" width="880" alt="Resonator network without and with confidence-guided filling">
</p>

Another puzzle at sparsity 0.7 (57 blank cells). Both sides use the same codebook and the same initial estimates, so their first iteration is identical.

- **Left: the resonator network alone.** This attempt ends with 8 cells in conflict. All 50 attempts on this puzzle fail.
- **Right: with confidence-guided filling (CF in the animation).** After every iteration from the second on, the stable blank cell with the highest probability is filled with its most probable number (light blue) and treated as a given, so that the number is removed from the candidate sets of the other cells of its row, column, and block. Each filled cell makes the remaining problem smaller. Here 23 cells are filled, and the puzzle is solved at iteration 25 of the first attempt.

---

## Part 2: coupled phase oscillators

### Coupled oscillator dynamics

When the resonator network is implemented with coupled oscillators [[3]](#references), each blank cell $c$ is represented by $D$ oscillators with phases $\boldsymbol{\phi}_c \in [0, 2\pi)^D$, and $e^{\mathrm{i}\boldsymbol{\phi}_c}$ takes the role of the estimate $\hat{\mathbf{x}}_c$. Written in terms of phases, the residual becomes

```math
\mathbf{r}_c = \frac{1}{3} \sum_{u \in \mathcal{U}_c} \exp\Big( \mathrm{i} \Big( \boldsymbol{\Theta} - \sum_{g \in \mathcal{G}_u} \boldsymbol{\theta}(d_g) - \sum_{q \in \mathcal{B}_u \setminus \lbrace c \rbrace} \boldsymbol{\phi}_q \Big) \Big),
```

where $\boldsymbol{\Theta} = \sum_{d=1}^{n} \boldsymbol{\theta}(d)$, $\mathcal{G}_u$ is the set of given cells of constraint $u$, $d_g$ is the number in given cell $g$, and the exponential is applied component-wise. The vector $\boldsymbol{\Theta}$ is the phase of $\mathbf{v}(1) \odot \cdots \odot \mathbf{v}(n)$: in a solved puzzle, the phases of the cells of every constraint add up to $\boldsymbol{\Theta}$ modulo $2\pi$. Subtracting the phases of the given cells and of the other blank cells from $\boldsymbol{\Theta}$ therefore unbinds all other cells of each constraint from its target vector, and the three results are averaged.

**Linear clean-up.** The input to the oscillators of cell $c$ is the residual multiplied by the *linear memory* $\mathbf{W}_c$ of the cell,

```math
\mathbf{h}_c = \mathbf{W}_c \, \mathbf{r}_c, \qquad
\mathbf{W}_c = \frac{1}{D} \sum_{d \in \mathcal{C}_c} \big( \mathbf{v}(d)\, \mathbf{v}(d)^{\top} - \mathbf{I}_D \big),
```

which stores the hypervectors of the candidate numbers of the cell. Since every component of an FHRR hypervector has unit magnitude, the diagonal of $\mathbf{v}(d) \mathbf{v}(d)^{\top}$ is $\mathbf{I}_D$, so that subtracting $\mathbf{I}_D$ removes self-coupling. Since the candidate sets are fixed by the givens, $\mathbf{W}_c$ does not change during the run. Together, the factors $1/3$ and $1/D$ normalize the input, so that $|\mathbf{h}_c|$ is of order one for every $D$.

**Phase dynamics.** With this input, the phases of the oscillators of each blank cell evolve as in the phasor networks of Noest [[5]](#references),

```math
\frac{d\boldsymbol{\phi}_c}{dt} = |\mathbf{h}_c| \odot \sin\big(\arg \mathbf{h}_c - \boldsymbol{\phi}_c\big),
```

where $|\cdot|$, $\arg$, and $\sin$ are applied component-wise. The phase of each oscillator rotates to minimize the difference between the angle of its input and its current state, at a speed regulated by the magnitude of the input. All blank cells evolve at once, in continuous time. Compared with the linear clean-up of the resonator network, the clean-up is the same apart from the removed self-coupling, and the magnitude normalization is replaced by continuous phase dynamics that rotate each phase towards that of its input.

**Softmax clean-up.** In the softmax clean-up, the weights are replaced by the masked softmax of the resonator network, computed from the magnitude of the complex similarity,

```math
\mathbf{h}_c = \sum_{d \in \mathcal{C}_c} p_c(d)\, \mathbf{v}(d), \qquad
s_c(d) = \big|\delta\big(\mathbf{v}(d), \mathbf{r}_c\big)\big| .
```

**Readout.** At any time $t$, each blank cell can be read out as the candidate number whose hypervector is most similar to the state of its oscillators,

```math
\hat{d}_c = \arg\max_{d \in \mathcal{C}_c} \big| \delta\big(\mathbf{v}(d), e^{\mathrm{i}\boldsymbol{\phi}_c}\big) \big| .
```

Since the magnitude of the complex similarity is used, this readout is invariant to a common phase offset: a cell whose phases equal those of the correct hypervector shifted by a constant still decodes to the correct number. In a physical implementation with coupled oscillators, the readout is only required once, at the end.

**SHIL and discretized codebook.** Sub-harmonic injection locking (SHIL) restricts the phases to $Q$ discrete values by adding a term to the phase dynamics,

```math
\frac{d\boldsymbol{\phi}_c}{dt} = |\mathbf{h}_c| \odot \sin\big(\arg \mathbf{h}_c - \boldsymbol{\phi}_c\big) - \frac{t^2}{\tau} \sin\big(Q \boldsymbol{\phi}_c\big),
```

where $t$ is the time and $\tau$ is a time constant. The strength of the SHIL term $t^2/\tau$ grows over time, so that each phase is gradually driven to one of the $Q$ locking phases $2\pi q/Q$, $q = 0, \dots, Q-1$, as in the discrete-state phasor networks [[6]](#references). The codebook is therefore discretized to the same $Q$ values, so that the hypervector of every number is a state that SHIL can lock to:

```math
\tilde{\mathbf{v}}(d) = e^{\mathrm{i}\tilde{\boldsymbol{\theta}}(d)}, \qquad
\tilde{\theta}_\ell(d) = \frac{2\pi}{Q} \left\lfloor \frac{Q\, \theta_\ell(d)}{2\pi} \right\rfloor ,
```

i.e., every phase $\theta_\ell(d)$ of $\mathbf{v}(d)$ is rounded down to a multiple of $2\pi/Q$. With SHIL, $\tilde{\mathbf{v}}(d)$ and $\tilde{\boldsymbol{\theta}}(d)$ replace $\mathbf{v}(d)$ and $\boldsymbol{\theta}(d)$ in the equations above, including the phases of the given cells. Without SHIL, the continuous codebook $\mathbf{v}(d)$ is used.

**Simulation.** The equations are integrated with the fourth-order Runge-Kutta method at a step of 0.1. In the animations, the clean-up is linear, $D = 1024$, $Q = 4$, and $\tau = 1.6 \times 10^5$, and an attempt ends at $t_1 = 800$, when the SHIL strength $t^2/\tau$ has grown to 4. An attempt solves the puzzle if the grid read out at $t_1$ is valid; otherwise, a new attempt starts from new random phases, with the same codebook, up to 50 attempts.

**How to read the animations:**
- **Left: the readout grid.** Givens are on gray, correct numbers black, and wrong numbers orange. The blue shading shows the similarity of the number read out in each cell. The outlined cell is the one whose oscillators are drawn on the right.
- **Middle: similarities over time.** For every blank cell, the similarity of its correct number (blue) and of its most similar wrong candidate (orange).
- **Right: phases over time.** The phases, modulo $2\pi$, of 32 of the 1024 oscillators of the outlined cell.

The time axis is linear up to $t = 150$ and logarithmic beyond.

### Without SHIL

<p align="center">
  <img src="assets/osc_linear_noshil_s06_seed49_run2.gif" width="1044" alt="Coupled oscillators with the linear clean-up, without SHIL">
</p>

The puzzle has sparsity 0.6 (49 blank cells), and the phases of the codebook are drawn uniformly from $[0, 2\pi)$. Attempt 1 ends with 10 wrong cells and attempt 2 with 6. In attempt 3, the similarity of every blank cell to its correct number rises to 1 by about $t = 100$. The grid stays valid until $t = 800$. The phases settle at arbitrary continuous values.

### With SHIL

<p align="center">
  <img src="assets/osc_linear_shil_s06_seed49_run2.gif" width="1044" alt="Coupled oscillators with the linear clean-up, with SHIL">
</p>

With $Q = 4$, SHIL drives every phase to one of the four locking phases $0$, $\pi/2$, $\pi$, and $3\pi/2$, and the phases of the codebook are rounded down to the same four values.

This is the same puzzle as above, and each attempt starts from the same phases as the matching attempt above. Attempt 1 ends with 25 wrong cells. Attempt 2 solves the puzzle. As the SHIL strength grows (dashed line, right axis), the phases of the outlined cell lock to the four locking phases (dotted lines).

---

## Part 3: Killer Sudoku

Killer Sudoku puzzles have no givens. The grid is partitioned into cages (dashed outlines): the numbers of a cage are all different and add up to the sum in its corner. The puzzles are from [Daily Killer Sudoku](https://www.dailykillersudoku.com), and the codebook has dimension $D$ = 10,000.

**45 rule.** Every row, column, and block sums to 45, so the cage sums fix the sums of some other groups of cells. This decodes some cells directly and adds new cages of up to three cells.

**Support-based deduction.** The target vector of every cage is the superposition of the bindings of its admissible number sets, i.e., of the sets of numbers that can fill it. The state of every cell is the superposition of the hypervectors of its candidate numbers. Unbinding the states of the other cells of a cage from its target vector and comparing the result with $\mathbf{v}(d)$ gives the *support* of number $d$ in a cell. The support approximately counts the admissible completions of the cage with $d$ in that cell, and a candidate is removed when its support falls below 0.5. Two rules use the rows, columns, and blocks: the number of a cell with a single candidate is removed from the other cells of its row, column, and block, and a number that only one cell of a constraint can still take is assigned to that cell.

**How to read the animations.** There is one frame per update of a cell. The first few frames of each kind are slow, and the rest are fast.
- **Left: the grid.** Small gray numbers are the remaining candidates, and red ones have just been removed. Large black numbers are decided. Yellow marks the cells decided in this step, and green the cells of the constraint in use.
- **Right: the update.** For deduction, the support of each candidate of the updated cell, with the threshold 0.5 as a dashed line. For the resonator network, the probabilities of the updated cell's candidates.

### Support-based deduction alone (difficulty 1)

<p align="center">
  <img src="assets/killer_deduction_d1_p94.gif" width="960" alt="Support-based deduction solving a Killer Sudoku puzzle of difficulty 1">
</p>

Puzzle 94, difficulty 1 of 10. The 45 rule decodes 6 cells and adds 31 new cages. Deduction then decides 14 cells by the end of its first round, 46 by the end of the second, and all 81 by the end of the third, without a single guess.

### Support-based deduction, then the resonator network (difficulty 10)

<p align="center">
  <img src="assets/killer_cf_rs_d10_p81.gif" width="960" alt="Killer Sudoku of difficulty 10 solved by the resonator network with confidence-guided filling and restarts">
</p>

Puzzle 81, difficulty 10 of 10. Harder puzzles have fewer and larger cages. Here the 45 rule decodes 2 cells and adds 16 new cages, and deduction stalls with 79 of the 81 cells undecided.

The resonator network then starts where deduction stalled. Its constraints are the rows, columns, blocks, cages, and new cages, and every open cell starts from a random hypervector. Each open cell shows its most probable number, faded if the network is uncertain. After every iteration from the second on, **confidence-guided filling** fills the stable cell of highest probability with its most probable number, and deduction runs again.

- **Attempt 1.** The fills r6c9 = 9 and r9c7 = 9 lead to a cell with no candidate left, a contradiction.
- **Attempt 2.** The network **restarts** where deduction stalled, from new random hypervectors and with the same codebook. The fills r8c1 = 9 and r7c3 = 3 let deduction decide every remaining cell. The puzzle is solved after 6 iterations and 4 fills in total.

---

## Code

The code and data behind the figures and tables of the paper are in [`code/`](https://github.com/zhewengao/osc_resonator_network/tree/main/code), with a guide to the script that makes each figure.

## References

[1] E. P. Frady, S. J. Kent, B. A. Olshausen, and F. T. Sommer, “Resonator Networks, 1: An Efficient Solution for Factoring High-Dimensional, Distributed Representations of Data Structures,” *Neural Computation*, vol. 32, no. 12, pp. 2311–2331, 2020, doi: [10.1162/neco_a_01331](https://doi.org/10.1162/neco_a_01331).

[2] S. J. Kent, E. P. Frady, F. T. Sommer, and B. A. Olshausen, “Resonator Networks, 2: Factorization Performance and Capacity Compared to Optimization-Based Methods,” *Neural Computation*, vol. 32, no. 12, pp. 2332–2388, 2020, doi: [10.1162/neco_a_01329](https://doi.org/10.1162/neco_a_01329).

[3] C. Kymn, C. Bybee, Z. Yun, D. Kleyko, and B. Olshausen, “Oscillator associative memories facilitate high-capacity, compositional inference,” in *New Frontiers in Associative Memories*, 2025.

[4] T. A. Plate, “Holographic Reduced Representations,” *IEEE Transactions on Neural Networks*, vol. 6, no. 3, pp. 623–641, 1995.

[5] A. J. Noest, “Phasor Neural Networks,” in *Neural Information Processing Systems (NIPS)*, 1987, pp. 584–591.

[6] A. J. Noest, “Discrete-State Phasor Neural Networks,” *Physical Review A*, vol. 38, no. 4, pp. 2196–2199, 1988.
