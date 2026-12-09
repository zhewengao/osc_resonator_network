"""Animated GIFs of the coupled oscillators with the linear clean-up solving a 9x9 Sudoku, without and with SHIL,
in the style of the example figures of the paper (fig_noshil_example, fig_shil_example).

Uses the model and integrator of ../2_coupled_oscillators/coupled_oscillators.ipynb (its definitions are loaded, nothing is run): D = 1024,
linear clean-up, RK4 with dt = 0.1, read-out every 1.0, t1 = 800 for both networks (as in the example figures);
without SHIL a uniform codebook, with SHIL (Q = 4, tau = 1.6e5) the same codebook draw rounded down to the Q levels.
Attempt a starts from the initial phases of restart_batch(..., a - 1) (attempt 1: run_arrays) with the same codebook,
so both GIFs start every attempt from the same initial phases.

Each frame, at time t of the current attempt:
  left    the read-out grid as in the example figures: givens on gray, correct digits black, wrong digits orange;
          blue shading = similarity of the read-out digit; the outlined cell is the one shown on the right
  middle  similarity |<v_d, x_c>|/D over time of every blank cell: the correct digit (blue) and the best wrong
          candidate (orange)
  right   phase (mod 2 pi) of 32 of the D oscillators of the outlined cell over time, evenly spaced in j as the 16 of
          the example figures; with SHIL the Q locking phases (dotted) and the SHIL strength t^2 / tau (dashed, right
          axis)
Time axis as in the paper: linear up to 150, logarithmic beyond.

  JAX_PLATFORMS=cpu python animate_oscillators.py                  # sparsity 0.7, puzzle seed 88, run 0, 2 attempts
  JAX_PLATFORMS=cpu python animate_oscillators.py --sparsity 0.6 --seed 49 --run 2 --attempts 50   # both solved
Writes output/osc_linear_{noshil,shil}_s07_seed88_run0.gif.
"""
import argparse, ast, io, json, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parent / "2_coupled_oscillators" / "coupled_oscillators.ipynb"
T1 = 800.0                                                   # both networks, as in the example figures
os.chdir(NOTEBOOK.parent)                                   # the notebook's OUT = results/ is relative
import matplotlib
matplotlib.use("Agg")


def load_notebook():
    """The constants and functions of the notebook up to the solvers (figures, prints and experiments dropped)."""
    nb = json.load(open(NOTEBOOK))
    g = {"__name__": "notebook"}
    for c in nb["cells"][:11]:
        if c["cell_type"] != "code":
            continue
        keep = []
        for n in ast.parse("".join(c["source"])).body:
            if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call):
                continue
            if isinstance(n, ast.If) and isinstance(n.test, ast.Name) and n.test.id.startswith("RUN_"):
                continue
            if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "_example" for t in n.targets):
                continue
            keep.append(n)
        exec(ast.unparse(ast.Module(body=keep, type_ignores=[])), g)
    return g


NB = load_notebook()
np, xp, jax = NB["np"], NB["xp"], NB["jax"]
import matplotlib.pyplot as plt                              # noqa: E402
from PIL import Image                                        # noqa: E402

BLUE, VERMILION, LIGHT, GREEN, OUTLINE = "#0072B2", "#D55E00", "#E6E6E6", "#2e7d32", "#7a5195"
LIN = 150.0                                                  # time axis: linear up to here, logarithmic beyond
N_PHASES = 32                                                # phases drawn of the outlined cell
PI_LABELS = ["0", "π/2", "π", "3π/2", "2π"]


def trace(p, run, shil, attempts, stop_when_solved):
    """Read-outs of the attempts: similarities (801, 81, 9), phases of the first blank cell (801, D), validity."""
    cfg = NB["osc_cfg"]("hebbian", shil, t1=T1)
    NB["check_step"](cfg)
    theta, phi0, _ = NB["run_arrays"](p, run, codebook_q=cfg.Q if shil else None)
    blank = p["blank"]
    sel = (int(blank[0]), np.arange(phi0.shape[-1]))
    fn = jax.jit(lambda th, p0: NB["_osc_single_jax"](th, p0, xp.asarray(p["cand"]), xp.asarray(p["free"]), cfg,
                                                      sel=sel))
    out = []
    for a in range(attempts):
        start = phi0.copy()
        if a > 0:                                            # restart_batch(..., attempt=a)
            rng_init, _ = [np.random.default_rng(s) for s in
                           np.random.SeedSequence([int(p["seed"]), int(run), 2026, int(a)]).spawn(2)]
            start[blank] = 2 * np.pi * rng_init.random((len(blank), start.shape[-1]))
        r = {k: np.asarray(v) for k, v in fn(xp.asarray(theta), xp.asarray(start.astype(NB["FLOAT"]))).items()}
        valid = r["valid"]
        first = int(valid.argmax()) if valid.any() else None
        print(f"  {'SHIL' if shil else 'no SHIL'}, attempt {a + 1}: valid at t1 = {T1:g}: {bool(valid[-1])}, "
              f"first valid read-out t = {first}", flush=True)
        out.append(dict(r, cfg=cfg))
        if stop_when_solved and valid[-1]:
            break
    return out


def time_axis(ax):
    """As shil_time_axis / fig_time_axis of the notebook: linear up to LIN, logarithmic beyond, up to t1 = 800."""
    ax.set_xscale("symlog", linthresh=LIN, linscale=1.6)
    ticks = [0, 50, 100, 150, 300, 800]
    ax.set_xticks(ticks); ax.set_xticklabels([str(t) for t in ticks])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlim(0, T1)


def frame_times(valid):
    ts = list(range(0, 150, 2)) + list(range(150, 300, 10)) + list(range(300, int(T1) + 1, 25))
    if valid.any():
        ts.append(int(valid.argmax()))
    return sorted(set(ts + [int(T1)]))


def render(p, attempts, shil, sparsity, path):
    blank, sol, cand = p["blank"], p["sol"], p["cand"]
    given = p["digits"] >= 0
    cell = int(blank[0])
    Q, tau = attempts[0]["cfg"].Q, attempts[0]["cfg"].tau
    ts_all = np.arange(int(T1) + 1, dtype=float)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    W, H = 11.6, 4.5
    images, durations = [], []
    name = "with SHIL" if shil else "without SHIL"
    for a, at in enumerate(attempts):
        sims = at["sims"]                                     # (801, 81, 9)
        D = at["phi_sel"].shape[1]
        grids = np.where(given[None], p["digits"][None], np.where(cand[None], sims, -1.0).argmax(-1))
        wrong = (grids[:, blank] != sol[blank]).sum(1)
        true = sims[:, blank, sol[blank]]
        other = np.max(np.where((cand[blank] & (np.arange(9) != sol[blank, None]))[None], sims[:, blank], 0.0), -1)
        j = np.linspace(0, D, N_PHASES, endpoint=False).astype(int)                     # evenly spaced in j
        ph = np.mod(at["phi_sel"][:, j], 2 * np.pi)
        ph = np.where(np.abs(np.diff(ph, axis=0, prepend=ph[:1])) > np.pi, np.nan, ph)     # break lines at wraps
        valid = at["valid"]
        solved = bool(valid[-1])
        ts = frame_times(valid)
        for k, ti in enumerate(ts):
            n = ti + 1                                        # read-outs drawn so far
            fig = plt.figure(figsize=(W, H), dpi=90)
            fig.patch.set_facecolor("white")
            fig.text(0.5, 0.975, f"Coupled oscillators, linear clean-up, {name}  ·  sparsity {sparsity:g} "
                     f"({len(blank)} blank cells)  ·  D = {D}", ha="center", va="top", fontsize=11.5,
                     fontweight="bold")
            status = (f"valid grid (solved: still valid at t1 = {T1:g})" if valid[ti] and ti == ts[-1] and solved else
                      "valid grid" if valid[ti] else f"{wrong[ti]} wrong")
            if ti == ts[-1] and not solved:
                status += "  →  restart" if a + 1 < len(attempts) else "  (no valid grid)"
            fig.text(0.5, 0.905, f"Attempt {a + 1} of up to 50  ·  t = {ti}/{T1:g}  ·  {status}", ha="center", va="top",
                     fontsize=10.5, color=GREEN if valid[ti] else "black")

            # read-out grid, as draw_grid of the notebook
            gx = fig.add_axes([0.01, 0.1, 0.265, 0.265 * W / H])
            g, conf = grids[ti], sims[ti, np.arange(81), grids[ti]]
            gx.set_xlim(-0.5, 8.5); gx.set_ylim(8.5, -0.5); gx.set_aspect("equal"); gx.axis("off")
            for c in range(81):
                rr, cc = divmod(c, 9)
                ok = g[c] == sol[c]
                face = LIGHT if given[c] else (0.0, 0.447, 0.698, 0.55 * float(np.clip(conf[c], 0, 1)))
                gx.add_patch(plt.Rectangle((cc - 0.5, rr - 0.5), 1, 1, facecolor=face, lw=0, zorder=0))
                gx.text(cc, rr, str(g[c] + 1), ha="center", va="center", fontsize=10.5, zorder=3,
                        color="black" if given[c] or ok else VERMILION,
                        fontweight="bold" if given[c] or not ok else "normal")
            for x in np.arange(-0.5, 9, 1):
                lw = 1.6 if (x + 0.5) % 3 == 0 else 0.4
                gx.plot([x, x], [-0.5, 8.5], color="k", lw=lw, zorder=2, solid_capstyle="butt")
                gx.plot([-0.5, 8.5], [x, x], color="k", lw=lw, zorder=2, solid_capstyle="butt")
            rr, cc = divmod(cell, 9)
            gx.add_patch(plt.Rectangle((cc - 0.44, rr - 0.44), 0.88, 0.88, fc="none", ec=OUTLINE, lw=2.2, zorder=4))

            # similarity of every blank cell to its correct digit and to its best wrong candidate
            sx = fig.add_axes([0.345, 0.14, 0.27, 0.66])
            for j in range(len(blank)):
                sx.plot(ts_all[:n], true[:n, j], color=BLUE, lw=0.6, alpha=0.55)
                sx.plot(ts_all[:n], other[:n, j], color=VERMILION, lw=0.6, alpha=0.55)
            sx.axvline(ti, color="0.3", lw=0.8, ls="--")
            sx.plot([], [], color=BLUE, lw=1.4, label="correct digit")
            sx.plot([], [], color=VERMILION, lw=1.4, label="best wrong candidate")
            sx.set_ylim(-0.02, 1.04)
            time_axis(sx)
            sx.set_xlabel("Time t"); sx.set_ylabel(r"Similarity $|\langle v_d, x_c\rangle|/D$")
            sx.legend(loc="upper left", fontsize=8, frameon=True, framealpha=0.95, edgecolor="0.8", fancybox=False,
                      handlelength=1.5)

            # phases of N_PHASES of the D oscillators of the outlined cell, as panel_phases of the notebook
            px = fig.add_axes([0.685, 0.14, 0.255 if shil else 0.29, 0.66])
            px.set_prop_cycle(color=plt.cm.viridis(np.linspace(0.05, 0.9, N_PHASES)))
            px.plot(ts_all[:n], ph[:n], lw=1.3, alpha=0.85)
            px.axvline(ti, color="k", lw=1.0, ls=":", zorder=4)
            for q in (range(Q + 1) if shil else []):
                px.axhline(2 * np.pi * q / Q, color="0.5", lw=0.5, ls=":")
            px.set_ylim(-0.15, 2 * np.pi + 0.15)
            px.set_yticks([np.pi * q / 2 for q in range(5)]); px.set_yticklabels(PI_LABELS)
            time_axis(px)
            px.set_xlabel("Time t")
            px.set_ylabel(r"Phase $\phi_{c,j}$ (mod $2\pi$), outlined cell" + f"\n{N_PHASES} of its {D} oscillators")
            if shil:
                p2 = px.twinx()
                p2.plot(ts_all[:n], ts_all[:n] ** 2 / tau, color="k", lw=1.0, ls="--")
                p2.set_ylim(0, T1 ** 2 / tau * 1.04)
                p2.set_ylabel(r"SHIL strength $t^2/\tau$ (dashed)")
                time_axis(p2)

            buf = io.BytesIO()
            fig.savefig(buf, format="png", facecolor="white")
            plt.close(fig)
            buf.seek(0)
            images.append(Image.open(buf).convert("RGB"))
            ms = 110 if ti < 150 else 180
            if ti == 0:
                ms = 900
            if k and valid[ti] and not valid[ts[k - 1]]:
                ms = 2000                                    # the first valid read-out
            if ti == ts[-1]:
                ms = 5000 if (solved or a + 1 == len(attempts)) else 1500
            durations.append(ms)
        print(f"  attempt {a + 1}: {len(ts)} frames", flush=True)
    # one palette for every frame (from a montage of frames), no dithering: pixels that do not change stay the same
    # index, so the GIF stores only the changed region of each frame
    pick = images[:: max(1, len(images) // 12)]
    montage = Image.new("RGB", (images[0].width, images[0].height * len(pick)))
    for i, im in enumerate(pick):
        montage.paste(im, (0, i * images[0].height))
    palette = montage.quantize(colors=255, method=Image.Quantize.MEDIANCUT)
    idx = [np.array(im.quantize(palette=palette, dither=Image.Dither.NONE)) for im in images]
    colors = palette.getpalette()[:255 * 3] + [255, 255, 255]           # index 255: transparent
    frames = []
    for i, a in enumerate(idx):                      # unchanged pixels transparent: the previous frame shows through
        b = a.copy()
        if i:
            b[a == idx[i - 1]] = 255
        f = Image.fromarray(b.astype(np.uint8), "P")
        f.putpalette(colors)
        frames.append(f)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=False,
                   disposal=1, transparency=255)
    check = Image.open(path)                         # the frames as a viewer composes them
    for i in (len(idx) // 2, len(idx) - 1):
        check.seek(i)
        assert (np.array(check.convert("RGB")) == np.array(palette.getpalette()[:765], np.uint8).reshape(-1, 3)[
            idx[i]]).all(), f"frame {i} differs"
    print(f"saved {path}: {len(images)} frames, {sum(durations) / 1000:.0f} s, {os.path.getsize(path) / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sparsity", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=88)
    ap.add_argument("--run", type=int, default=0)
    ap.add_argument("--attempts", type=int, default=2, help="most attempts of each network (stops when solved)")
    args = ap.parse_args()
    p = next(q for q in NB["puzzles"](args.sparsity) if int(q["seed"]) == args.seed)
    print(f"sparsity {args.sparsity}, seed {args.seed}, run {args.run}: {len(p['blank'])} blank cells", flush=True)
    tag = f"s{str(args.sparsity).replace('.', '')}_seed{args.seed}_run{args.run}"
    base = trace(p, args.run, False, args.attempts, stop_when_solved=True)
    shil = trace(p, args.run, True, args.attempts, stop_when_solved=True)
    for flag, attempts in ((False, base), (True, shil)):
        path = HERE / "output" / f"osc_linear_{'shil' if flag else 'noshil'}_{tag}.gif"
        path.parent.mkdir(exist_ok=True)
        render(p, attempts, flag, args.sparsity, path)


if __name__ == "__main__":
    main()
