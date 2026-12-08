"""The Phase 8 resonator (resonator_experiments.ipynb, cell 23: solve_sudoku) with a choice of clean-up.

cleanup = "softmax"    : the original (Eqs. 10-13): p = masked softmax(beta * Re cos(r, v_d)), x <- g(sum_d p_d v_d);
                         read-out argmax_d p_d. Used to check that this copy reproduces results/phase8_new.csv.
cleanup = "linear"     : x <- g(W_C r / D), W_C = sum_{d in C} (v_d v_d^H - I)  (Eqs. 16-17 of the oscillators):
                         a_d = v_d^H r / D (complex), y = sum_{d in C} a_d v_d - |C| / D * r;
                         read-out argmax_{d in C} |a_d|.
cleanup = "linear_noI" : the same without -I, y = sum_{d in C} a_d v_d (the classic resonator network).
Everything else is the Phase 8 solver: unique puzzle from make_puzzle(seed), codebook and random initial phases from
torch.manual_seed(seed), asynchronous updates in a new random order each iteration (generator seeded by seed),
residual r = g(sum of the row, column and box messages), up to max_iters iterations, stop at the first valid grid.
update = "sync": every blank cell computes its residual from the estimates of the previous iteration and all blank
cells change together (the order then has no effect); "async" (default): the Phase 8 update described above.
"""
import math, os, sys
import numpy as np
import torch, torchhd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "common"))
from sudoku_init import make_puzzle


def make_codebook(n, D, method="random"):
    if method == "random":
        return torchhd.FHRRTensor.random(n, D)
    raise ValueError(method)


def unit_target(sd, codebook, k):
    missing = sd.unit_missing[k]
    if not missing:
        return torchhd.FHRRTensor.identity(1, codebook.shape[-1])[0]
    return torchhd.multibind(codebook[torch.tensor(missing) - 1])


def solve_sudoku(n, sparsity, D, max_iters, seed, beta=2.0, cleanup="softmax", sd=None, attempt=0, init="random",
                 update="async", start_grid=None, trace=None, stop=True, trace_p=None):
    """Iteration at which the read-out grid first became a valid solution (None if never).
    attempt > 0: restart - same puzzle and codebook, new initial vectors and update order from (seed, attempt, 2026)
    (attempt 0 is the Phase 8 run itself).
    init: "random" (Phase 8: random phases) or "superposition" (each blank cell starts as g(sum of the codewords of
    its candidate digits); the codebook and update order are the same as with "random"), or "grid" (each blank cell
    starts as the codeword of its digit in start_grid).
    trace: a list that receives the read-out grid after every iteration; trace_p: a list that receives P (the read-out
    values: |a_d| for the linear clean-up, p_d for the softmax) after every iteration. stop=False: keep iterating after
    the first valid grid (the return value is still the first valid iteration).
    With sd given, seed sets only the codebook, the initial vectors and the update order."""
    torch.set_num_threads(1)
    if sd is None:
        sd = make_puzzle(n=n, sparsity=sparsity, unique=True, seed=seed)
    torch.manual_seed(seed)
    codebook = make_codebook(n, D)
    targets = torch.stack([unit_target(sd, codebook, k) for k in range(3 * n)])

    puz = torch.as_tensor(sd.puzzle.ravel())
    blank = puz == 0
    blank_cells = sd.blank_cells.tolist()
    cell_units = sd.cell_units
    others = {(c, k): [o for o in sd.units[k].tolist() if blank[o] and o != c]
              for c in blank_cells for k in cell_units[c]}
    cand = torch.zeros(n * n, n, dtype=torch.bool)
    for c in blank_cells:
        ok = set(range(1, n + 1))
        for k in cell_units[c]:
            ok &= set(sd.unit_missing[k])
        cand[c, torch.tensor(sorted(ok)) - 1] = True

    rs = int(np.random.SeedSequence((seed, attempt, 2026)).generate_state(1)[0]) if attempt else seed
    if attempt:
        torch.manual_seed(rs)
    X = codebook[puz.clamp(min=1) - 1].clone()
    if init == "superposition":                           # normalized bundle of the candidate codewords
        X[blank] = torchhd.normalize(torchhd.multibundle(codebook.unsqueeze(0) * cand[blank].unsqueeze(-1).float()))
    elif init == "random":
        X[blank] = torchhd.FHRRTensor.random(len(blank_cells), D)
    elif init == "grid":                                  # the codewords of the digits of start_grid
        X[blank] = codebook[torch.as_tensor(np.asarray(start_grid).ravel())[blank] - 1]
    else:
        raise ValueError(init)
    P = torch.zeros(n * n, n)
    V = codebook.as_subclass(torch.Tensor)                   # plain complex tensor for the linear clean-up
    Vc = V.conj()
    linear = cleanup.startswith("linear")
    zero_diag = cleanup == "linear"

    if update not in ("async", "sync"):
        raise ValueError(update)
    g = torch.Generator().manual_seed(rs)
    first = None
    for it in range(1, max_iters + 1):
        Xs = X.clone() if update == "sync" else X             # sync: read the estimates of the previous iteration
        for idx in torch.randperm(len(blank_cells), generator=g).tolist():
            c = blank_cells[idx]
            msgs = [torchhd.bind(targets[k], torchhd.multibind(Xs[others[c, k]]).inverse())
                    if others[c, k] else targets[k] for k in cell_units[c]]
            residual_norm = torchhd.normalize(torchhd.multibundle(torch.stack(msgs)))
            if not linear:
                similarity = torchhd.cosine_similarity(residual_norm, codebook).real.float()
                P[c] = torch.softmax((beta * similarity).masked_fill(~cand[c], float("-inf")), dim=0)
                X[c] = torchhd.normalize(torchhd.multibundle(codebook * P[c].unsqueeze(1)))
            else:
                r = residual_norm.as_subclass(torch.Tensor)
                a = (Vc @ r) / D * cand[c]                    # a_d = v_d^H r / D on the candidates, 0 elsewhere
                y = a @ V                                     # sum_d a_d v_d
                if zero_diag:
                    y = y - cand[c].sum() / D * r             # the -I of W_C
                X[c] = torch.polar(torch.ones(D), y.angle()).as_subclass(torchhd.FHRRTensor)   # g(y), as normalize
                P[c] = a.abs().masked_fill(~cand[c], -1.0)
        grid = puz.clone()
        grid[blank] = P[blank].argmax(dim=1) + 1
        if trace is not None:
            trace.append(grid.reshape(n, n).numpy().copy())
        if trace_p is not None:
            trace_p.append(P.numpy().copy())
        if sd.check(grid.reshape(n, n).numpy()):
            if stop:
                return it
            first = first or it
    return first
