# Code for "Solving Sudoku Using Oscillatory Resonator Networks"

This folder holds the code and the data behind the figures and tables of the paper and its Supplementary Material,
arranged by the sections of the paper. Every figure can be redrawn from the data in the `results/` folders in
seconds to minutes. The scripts that produced the data are included too; rerunning them takes many CPU hours, and
many GPU hours for the coupled oscillators. Every run is seeded, so a rerun reproduces the stored rows.

## Setup

```
pip install -r requirements.txt        # Python 3.12
```

- The coupled oscillators are simulated with JAX, on a GPU if there is one. `JAX_PLATFORMS=cpu` runs them on the
  CPU, which is enough to redraw the figures.
- Killer Sudoku puzzles are downloaded from [Daily Killer Sudoku](https://www.dailykillersudoku.com) the first time
  they are used and cached in `3_killer_sudoku/puzzles/`, which is not part of the repository.
- Paths are relative: run a script from its own folder, and open a notebook from its folder (as Jupyter does).

## Layout

```
common/                          the Sudoku class and the puzzle generator (sudoku_init.py)
1_resonator_network/             the resonator network for classical Sudoku
    resonator_experiments.ipynb  the solver, step by step, and its sweeps (Phases 1-14)
    data_collect.py              success rate of every puzzle at every D
    confidence_fixing.py         restarts and confidence-guided filling
    ablation.ipynb               elimination, naked singles and the resonator network
    linear_cleanup/              Supplementary Material: linear clean-up, initialization, updates, stuck grids
    results/
2_coupled_oscillators/           the resonator network as coupled phase oscillators
    coupled_oscillators.ipynb    model, solvers, Experiments 1-5
    run_cell.py                  runs a script of cells/ with the definitions of the notebook
    cells/                       the later experiments and the figures
    osc_stuck_escape_fig.py      Supplementary Material figures
    osc_repeated_codebook_fig.py
    results/
3_killer_sudoku/                 Killer Sudoku
    killer_sudoku_init.py        puzzles from dailykillersudoku.com
    killer_sudoku_with_givens.ipynb  the resonator network with some cells given
    killer_sudoku_no_givens.ipynb    the 45 rule, support-based deduction, and the resonator network where it stalls
    killer_45.py                 the 45 rule as givens and new cages for the resonator network
    killer_confidence_fixing.py  support-based deduction, then the resonator network with filling and restarts
    killer_table1.py             Table I
    results/
figures/plot_figure.ipynb        the figures drawn from the results of several sections
animations/                      the animations of the project page
```

## Figures and tables

Figures are named by their file in the paper's LaTeX source. Figures drawn by `figures/plot_figure.ipynb` are saved
to `figures/output/`; the others go to the `results/` folder of their section.

### Main text

| Figure | Drawn by | Data |
|---|---|---|
| A 9×9 puzzle and its solution (`sudoku_example`) | `figures/plot_figure.ipynb`, "Figure 1" → `sudoku_example_ieee` | generated puzzle |
| A Killer Sudoku and its solution (`killer_sudoku_example`) | `figures/plot_figure.ipynb`, "An example Killer Sudoku" → `killer_example_ieee` | puzzle 94 |
| Resonator networks on 4×4, 9×9 and 16×16 puzzles (`summary_main_ieee`) | `figures/plot_figure.ipynb`, "The six figures above as two" | `1_resonator_network/results/`: `phase8_new.csv`, `data_collect.csv`, `data_collect_uni_false.csv`; (c) `haverkort_protocol.csv` |
| Puzzles solved against sparsity: elimination, naked singles, restarts, confidence-guided filling (`ablation_combined_50`) | `1_resonator_network/ablation.ipynb`, section 5 → `ablation_combined` | `confidence_fixing_success.csv`, `ablation_hard_puzzles.json` |
| Two runs of the coupled oscillators, without and with SHIL (`fig_shil_noshil_example`) | `2_coupled_oscillators`: `python run_cell.py cells/fig_shil_noshil_example.py` | `fig_main_s06_sim.npz` (simulated again if missing) |
| Coupled oscillators against sparsity (`fig_sparsity_restart50_1x4`) | `python run_cell.py cells/fig_sparsity_restart50.py` | `e1_success*.csv` |
| Killer Sudoku solved (`killer_sudoku_result_ieee_2500`) | `figures/plot_figure.ipynb`, "the three results in one figure" → `killer_sudoku_result_ieee` | `3_killer_sudoku/results/`: (a) `killer_20puzzles_d*.csv`, `killer_45_difficulty.csv`; (b) `killer_vsa_difficulty.csv`; (c) `killer_cf_100.csv`, `killer_rs_100.csv` |
| Table I: cages and the 45 rule | `3_killer_sudoku`: `python killer_table1.py` | `killer_45_puzzles.json` |

### Supplementary Material

| Figure | Drawn by | Data |
|---|---|---|
| Success rate against the search space (`success_vs_space_ieee`) | `figures/plot_figure.ipynb` | `data_collect.csv`, `data_collect_uni_false.csv` |
| Softmax sharpness and synchronous updates (`summary_supp_ieee`) | `figures/plot_figure.ipynb`, "The six figures above as two" | `phase13_beta.csv`, `sync_vs_async.csv` |
| Softmax against linear clean-up (`summary_linear_cleanup_ieee`) | `1_resonator_network/linear_cleanup`: `python linres_fig.py` | `phase8_new.csv`, `phase8_linear.csv` |
| Stuck grids of the resonator network (`stuck_escape_9x9_ieee`) | `python stuck_example.py`, then `python stuck_escape_fig.py` | `stuck_escape_9x9.csv`, `stuck_grids_9x9.pkl` |
| Random and superposition start (`resonator_cleanup_superpos4_restart50_9x9_ieee`) | `python linres_compare4_fig.py` | `phase8_*_superpos*.csv`, `phase8_*_restart50_9x9.csv` |
| Synchronous updates from both starts (`resonator_sync_superpos_restart50_9x9_ieee`) | `python linres_sync_superpos_restart_fig.py` | `phase8_*_sync*.csv` |
| SHIL parameters and number of oscillators (`fig_shil_sweeps_grid_size`) | `2_coupled_oscillators`: `python run_cell.py cells/fig_shil_sweeps.py` | `e3_shil_q*.csv`, `e4_dimension*.csv`, `e5_shil_tau*.csv` |
| Stuck grids of the coupled oscillators (`osc_stuck_escape_9x9_ieee`) | `python osc_stuck_escape_fig.py` | `osc_stuck_*_9x9.*` |
| Repeated codebook (`osc_repeated_codebook_9x9_ieee`) | `python osc_repeated_codebook_fig.py` | `osc_repeated_codebook_notwin_9x9.csv`, `e4_dimension.csv` |
| Three Killer Sudokus (`killer_examples_ieee_3`) | `figures/plot_figure.ipynb`, "Three example Killer Sudokus" | puzzles 10, 8 and 3 |

The figure of the 45 rule on puzzle 94 (`Figure_decode_killer_sudoku_examples_puzzel_94`) was drawn by hand.

## Rerunning the experiments

### 1. Resonator network (`1_resonator_network/`)

- `resonator_experiments.ipynb`: Phase 8 writes `phase8_new.csv` (success rate against sparsity and D), Phase 11
  `sync_vs_async.csv`, Phase 12 `phase12_search_space.csv` and Phase 13 `phase13_beta.csv`.
- `python data_collect.py --sizes 4 9` writes `data_collect.csv`, and
  `python data_collect.py --sizes 16 --non-unique --csv results/data_collect_uni_false.csv` the 16×16 runs
  (stopped during sparsity 0.35).
- `python haverkort_protocol.py --dim 100` writes `haverkort_protocol.csv`: the resonator network under the
  benchmark protocol of Haverkort et al. (arXiv:2508.02250), for the comparison with their oscillatory and Hopfield
  networks. Per grid size, 10 solved grids, 100 random maskings per grid and sparsity 0.1-0.5 (a unique solution is not
  required), 10 runs per puzzle; every run records whether it reaches a valid grid and whether that is the original.
- `ablation.ipynb` runs elimination and naked singles on 1000 puzzles per sparsity, finds the puzzles that each rule
  cannot solve (`ablation_hard_puzzles.json`), runs the resonator network on all of them with `confidence_fixing.solve`
  (with and without restarts and confidence-guided filling, at most 50 iterations per attempt and 2500 in total),
  caches these runs in `confidence_fixing_success.csv`, and draws the figure. Runs already in the CSV are not
  repeated.
- In `linear_cleanup/` (settings are environment variables):
  - `python linres_sweep.py` writes `phase8_linear.csv`.
  - `CL=linear_noI python linres_sweep_superpos.py` and `CL=softmax python linres_sweep_superpos.py` write
    `phase8_{CL}_superpos.csv`; with `UPDATE=sync`, `phase8_{CL}_superpos_sync.csv`.
  - `CL=... INIT=random|superposition UPDATE=async|sync python linres_restart.py` writes the runs with up to 50
    attempts, `phase8_{CL}[_superpos][_sync]_restart50_9x9.csv`.
  - `python stuck_find.py`, `python stuck_escape.py` and `python stuck_example.py`, in this order, write
    `stuck_grids_9x9.pkl`, `stuck_escape_9x9.csv` and `stuck_example_seed22.pkl`.

### 2. Coupled oscillators (`2_coupled_oscillators/`)

`coupled_oscillators.ipynb` holds the model and runs Experiments 1-5 when their `RUN_...` switches are set:
`e1_success.csv`, `e3_shil_q*.csv`, `e4_dimension*.csv`, `e5_shil_tau*.csv` and, with `RUN_SIZE`, the runs of the
softmax clean-up `*_softmax_size.csv`. The scripts in `cells/` run with the definitions of the notebook,
`python run_cell.py cells/<script>.py`, settings again as environment variables. The restarts of the figure of the
coupled oscillators against sparsity were added in stages; a restart draws new initial phases from (puzzle seed, run,
attempt), so every stage repeats the attempts before it:

| Script | Writes |
|---|---|
| `osc_restart_cell.py`, `osc_restart_linear_cell.py` | attempts 2-10: `e1_success_softmax_size_restart.csv`, `e1_success_linear_restart.csv` |
| `restart50_cell.py` | attempts 11-50 at sparsity 0.4-0.7: `e1_success_restart50.csv` |
| `K=0` ... `K=3`: `osc_restart50_s005_cell.py` | sparsity 0.15, 0.25, ..., 0.65: `e1_success_restart50_s005_v{K}.csv` |
| `linres_osc_cell.py`; with `SPARS=0.15,0.25,0.35,0.45,0.55,0.65 LIN_OUT=e1_success_linres_restart50_s005.csv` | the resonator network with the linear clean-up: `e1_success_linres_restart50*.csv` |
| `E4R50_S=0.6` and `E4R50_S=0.5 E4R50_CSV=e4_dimension_restart50_s05.csv`: `e4_restart50_cell.py`, then `restart50_d64_cell.py` | `e4_dimension_restart50*.csv`, `e1_success_restart50_d64.csv` |
| `osc_stuck_escape_cell.py`; then `MODE=example` | `osc_stuck_grids_9x9.npz`, `osc_stuck_escape_9x9.csv`; `osc_stuck_example_9x9.npz` |
| `NOTWIN=1 osc_repeated_codebook_cell.py` (`NOTWIN=0`: the copies of an oscillator stay coupled) | `osc_repeated_codebook_notwin_9x9.csv` (`osc_repeated_codebook_9x9.csv`) |

### 3. Killer Sudoku (`3_killer_sudoku/`)

- `killer_sudoku_with_givens.ipynb`, Step 6, writes `killer_20puzzles_d{1,4,7,10}.csv`, and `python killer_45.py`
  writes `killer_45_difficulty.csv` and `killer_45_puzzles.json`.
- `killer_sudoku_no_givens.ipynb`, Step 9, writes `killer_vsa_difficulty.csv`.
- `python killer_confidence_fixing.py --puzzles 100 --seeds 1 --csv results/killer_cf_100.csv`, and the same with
  `--no-fixing --csv results/killer_rs_100.csv`: support-based deduction, then the resonator network with and
  without confidence-guided filling, with restarts, at most 2500 iterations in total.

## Animations (`animations/`)

`python animate_resonator.py`, `python animate_cf.py`, `python animate_oscillators.py` and
`python animate_killer.py` write the animations of the project page to `animations/output/`.
