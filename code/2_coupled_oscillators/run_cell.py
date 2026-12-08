"""Run a script of cells/ with the constants and functions of coupled_oscillators.ipynb.

Every code cell of the notebook is executed without its experiments (`if RUN_...:` blocks) and without its top-level
figure and check calls, so nothing is simulated or saved; then the cell script runs in the same namespace, so it can use
the notebook's solvers, settings and CSV helpers. Outputs go to results/ (the notebook's OUT), next to this file.

  python run_cell.py cells/fig_sparsity_restart50.py
  K=2 python run_cell.py cells/osc_restart50_s005_cell.py      # settings of a cell script come from the environment
"""
import ast, json, os, sys
import matplotlib
matplotlib.use("Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
NOTEBOOK = os.path.join(HERE, "coupled_oscillators.ipynb")
DROP_CALLS = {"main_figure", "main_figure_s06", "plot_e1", "plot_e3", "plot_e4", "plot_e5", "print_table",
              "shil_summary", "check_model", "row_example", "shil_sweeps", "softmax_q2_figure", "q_variation",
              "shil_sweeps_grid", "dimension_dynamics", "cell_phases", "sparsity_sweep"}


def defs_only(s):
    """The cell without top-level calls of figure / check functions and without `if RUN_...:` blocks (experiments)."""
    keep = []
    for n in ast.parse(s).body:
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and getattr(n.value.func, "id", None) in DROP_CALLS:
            continue
        if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id.startswith("RUN_"):
            continue
        if isinstance(n, ast.For) and any(f in ast.unparse(n) for f in ("row_example", "shil_sweeps")):
            continue
        keep.append(n)
    return ast.unparse(ast.Module(body=keep, type_ignores=[]))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    cell_path = os.path.abspath(sys.argv[1])
    os.chdir(HERE)                                         # the notebook's OUT = Path("results") is relative
    nb = json.load(open(NOTEBOOK))
    g = {"__name__": "__main__"}
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code" and i != 17:          # cell 17 only prints the settings paragraph of the paper
            exec(defs_only("".join(c["source"])), g)
    g["__file__"] = cell_path
    exec(compile(open(cell_path).read(), cell_path, "exec"), g)
