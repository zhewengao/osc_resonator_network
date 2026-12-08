# Solving Sudoku with resonator networks and coupled oscillators

These animations show how a resonator network solves 9×9 Sudoku puzzles. Part 1 shows it as a discrete-time algorithm on hypervectors, and Part 2 as a network of coupled phase oscillators that computes the same thing in continuous time. Part 3 shows Killer Sudoku, where support-based deduction runs first and the resonator network takes over when deduction stalls.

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

## Part 3: Killer Sudoku

Killer Sudoku puzzles have no givens. The grid is divided into cages (dashed outlines): the digits of a cage are all different and add up to the number in its corner. The puzzles are from [Daily Killer Sudoku](https://www.dailykillersudoku.com), and the codewords have *D* = 10,000 elements.

**45 rule.** Every row, column and box sums to 45, so the cage sums fix the sums of some other groups of cells. This decodes some cells directly and adds new cages of up to three cells.

**Support-based deduction.** Every cage is represented by a target: the bundle of the bindings of all groups of digits that can fill it. Every cell is represented by the bundle of its candidates. Unbinding the other cells of a cage from its target and comparing the result with **v**<sub>*d*</sub> gives the *support* of digit *d* in a cell. The support approximately counts the ways to complete the cage with *d* in that cell, and a candidate is removed when its support falls below 0.5. Two rules use the rows, columns and boxes: a decided digit is removed from the other cells of its row, column and box, and a digit that only one cell of a unit can still take is placed there.

**How to read the animations.** There is one frame per update of a cell. The first few frames of each kind are slow, and the rest are fast.
- **Left: the grid.** Small gray digits are the candidates left, and red ones have just been removed. Large black digits are decided. Yellow marks the cells decided in this step, and green the cells of the constraint in use.
- **Right: the update.** For deduction, the support of each candidate of the updated cell, with the threshold 0.5 as a dashed line. For the resonator network, the probabilities of the updated cell's candidates.

### Support-based deduction alone (difficulty 1)

<p align="center">
  <img src="assets/killer_deduction_d1_p94.gif" width="960" alt="Support-based deduction solving a Killer Sudoku puzzle of difficulty 1">
</p>

Puzzle 94, difficulty 1 of 10. The 45 rule decodes 6 cells and adds 31 new cages. Deduction then decides 14 cells by the end of its first round, 46 by the end of the second and all 81 by the end of the third, without a single guess.

### Support-based deduction, then the resonator network (difficulty 10)

<p align="center">
  <img src="assets/killer_cf_rs_d10_p81.gif" width="960" alt="Killer Sudoku of difficulty 10 solved by the resonator network with confidence-guided filling and restarts">
</p>

Puzzle 81, difficulty 10 of 10. Harder puzzles have fewer and larger cages. Here the 45 rule decodes 2 cells and adds 16 new cages, and deduction stalls with 79 of the 81 cells undecided.

The resonator network then starts where deduction stalled. Its constraints are the rows, columns, boxes, cages and new cages, and every open cell starts from a random hypervector. Each open cell shows its most probable digit, faded if the network is uncertain. After every iteration from the second on, **confidence-guided filling** fixes the most confident cell whose most probable digit has not changed, and deduction runs again.

- **Attempt 1.** The fills r6c9 = 9 and r9c7 = 9 lead to a cell with no candidate left, a contradiction.
- **Attempt 2.** The network **restarts** where deduction stalled, from new random hypervectors and with the same codewords. The fills r8c1 = 9 and r7c3 = 3 let deduction decide every remaining cell. The puzzle is solved after 6 iterations and 4 fills in total.

---

## Code

The code and data behind the figures and tables of the paper are in [`code/`](https://github.com/zhewengao/osc_resonator_network/tree/main/code), with a guide to the script that makes each figure.
