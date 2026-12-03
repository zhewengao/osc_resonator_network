# Solving Sudoku with resonator networks and coupled oscillators

These animations show how a resonator network solves 9×9 Sudoku puzzles. Part 1 shows it as a discrete-time algorithm on hypervectors, and Part 2 as a network of coupled phase oscillators that computes the same thing in continuous time.

## How the network represents a Sudoku

- **Digits are random hypervectors.** Each digit *d* = 1, …, 9 gets a codeword **v**<sub>*d*</sub>. A codeword is a vector of *D* complex numbers of magnitude 1, each with a random phase. In high dimensions such random codewords are nearly orthogonal.
- **Binding is element-wise multiplication** (⊙). Multiplying by the complex conjugate undoes it (unbinding).
- **Each row, column and box has a target.** The target **t**<sub>*u*</sub> of unit *u* is the binding of the codewords of the digits missing from that unit. When the unit's blank cells hold the right digits, their codewords bind to exactly **t**<sub>*u*</sub>, whichever cell holds which digit.
- **Each blank cell has an estimate.** Blank cell *c* holds a phasor vector **x**<sub>*c*</sub>, which starts random. Its candidates *C*<sub>*c*</sub> are the digits not yet given in its row, column or box.

## One update of a blank cell

1. **Unbind.** For each of its three units, the cell unbinds the current estimates of the unit's other blank cells from the target: **t**<sub>*u*</sub> ⊙ ∏ conj(**x**<sub>*c′*</sub>). If those cells were right, the result is exactly the codeword of the digit cell *c* needs. The three messages (row, column, box) are combined into the residual **r**<sub>*c*</sub>.
2. **Clean up.** The residual is compared with the codewords of the candidate digits. A softmax turns the similarities into weights *p*<sub>*c*</sub>(*d*), and the new estimate is the weighted sum Σ<sub>*d*</sub> *p*<sub>*c*</sub>(*d*) **v**<sub>*d*</sub>, normalised element by element.
3. **Read out.** The cell's digit is the candidate with the largest weight.

The cells are updated one at a time, in a new random order every iteration, and each update uses the latest estimates of the others. The network stops as soon as the read-out grid is a valid solution.

---

## Part 1: the resonator network

### Restarts

<p align="center">
  <img src="assets/resonator_restart_s07_seed36.gif" width="506" alt="Resonator network with restarts">
</p>

This puzzle has sparsity 0.7: 57 of the 81 cells are blank. The codewords have *D* = 10,000 elements.

**How to read it.** Each frame is the grid after one iteration. Givens are black on gray. Each blank cell shows its most likely digit:
- blue if no other cell in its row, column or box has the same digit;
- red if one does;
- faded if the network is still uncertain.

The plot below the grid counts the blank cells in conflict over all iterations.

**What happens.** An attempt can settle in a state with a few conflicts that it never leaves. After 50 iterations without a valid grid, the network **restarts** from new random estimates, keeping the same codewords. Here attempts 1–4 get stuck. Attempt 5 solves the puzzle at its iteration 25, after 225 iterations in total.

### Confidence fixing

<p align="center">
  <img src="assets/resonator_cf_s07_seed445.gif" width="880" alt="Resonator network without and with confidence fixing">
</p>

Another puzzle at sparsity 0.7 (57 blank cells). Both sides use the same codewords and the same starting estimates, so their first iteration is identical.

- **Left: the plain resonator network.** This attempt ends with 8 cells in conflict. All 50 attempts on this puzzle fail.
- **Right: with confidence fixing (CF).** After every iteration from the second on, CF picks the most confident blank cell whose digit has not changed since the iteration before. It fixes that cell to its digit (light blue) and removes the digit from the candidates of the cell's row, column and box. Each fixed cell makes the remaining problem smaller. Here 23 cells are fixed, and the puzzle is solved at iteration 25 of the first attempt.

---

## Part 2: coupled phase oscillators

The same computation can run on a network of coupled oscillators. Each element of a cell's estimate becomes one oscillator: **x**<sub>*c*</sub> = e<sup>*i***φ**<sub>*c*</sub></sup>, with *D* = 1024 oscillator phases per cell. Unbinding then becomes adding and subtracting phases.

**Linear clean-up.** The oscillators use a linear clean-up in place of the softmax. The input to cell *c* is

**h**<sub>*c*</sub> = **W**<sub>*c*</sub> **r**<sub>*c*</sub> / *D*, with **W**<sub>*c*</sub> = Σ<sub>*d* ∈ *C*<sub>*c*</sub></sub> (**v**<sub>*d*</sub> **v**<sub>*d*</sub><sup>H</sup> − **I**).

**W**<sub>*c*</sub> is built from the cell's candidate codewords, and the −**I** sets its diagonal to zero.

**Phase dynamics.** Every oscillator is pulled towards the phase of its input:

d*φ*/d*t* = |*h*| sin(arg *h* − *φ*).

**Read-out and restarts.** A cell's digit is the candidate with the largest |⟨**v**<sub>*d*</sub>, **x**<sub>*c*</sub>⟩| / *D*. An attempt runs until *t* = 800. If the grid is valid then, the puzzle is solved; otherwise the oscillators restart from new random phases.

**How to read the animations:**
- **Left: the read-out grid.** Givens are on gray, correct digits black and wrong digits orange. The blue shading shows the similarity of each cell's read-out digit. The outlined cell is the one whose oscillators are drawn on the right.
- **Middle: similarities over time.** For every blank cell, the similarity of the correct digit (blue) and of the best wrong candidate (orange).
- **Right: phases over time.** The phases (mod 2π) of the 1024 oscillators of the outlined cell.

The time axis is linear up to *t* = 150 and logarithmic beyond.

### Without SHIL

<p align="center">
  <img src="assets/osc_linear_noshil_s06_seed49_run2.gif" width="1044" alt="Coupled oscillators with the linear clean-up, without SHIL">
</p>

The puzzle has sparsity 0.6 (49 blank cells), and the codeword phases are uniformly random. Attempt 1 ends with 10 wrong cells and attempt 2 with 6. In attempt 3 the similarity of the correct digit of every cell rises to 1 by about *t* = 100. The grid stays valid until *t* = 800. The phases settle at arbitrary continuous values.

### With SHIL

<p align="center">
  <img src="assets/osc_linear_shil_s06_seed49_run2.gif" width="1044" alt="Coupled oscillators with the linear clean-up, with SHIL">
</p>

**SHIL (sub-harmonic injection locking)** adds a term −(*t*<sup>2</sup>/*τ*) sin(*Q* *φ*) to every oscillator, with *Q* = 4 and *τ* = 1.6 × 10<sup>5</sup>. The term grows with time and pulls every phase to one of the four levels 0, π/2, π and 3π/2, so the final state is discrete. The codeword phases are rounded down to the same four levels.

This is the same puzzle as above, and each attempt starts from the same phases as the matching attempt above. Attempt 1 ends with 25 wrong cells. Attempt 2 solves the puzzle. As the SHIL strength grows (dashed line, right axis), the phases of the outlined cell lock to the four levels (dotted lines).

---

## Settings of the animations

| | Resonator network | Coupled oscillators |
|---|---|---|
| Codeword length *D* | 10,000 | 1024 |
| Clean-up | softmax (*β* = 2) | linear, **W**<sub>*c*</sub> |
| One attempt | up to 50 asynchronous iterations | integration (RK4, d*t* = 0.1) up to *t* = 800 |
| Restarts | up to 50 attempts, new random estimates | up to 50 attempts, new random phases |
| Puzzles | 9×9, unique solution, sparsity = fraction of blank cells | same |
