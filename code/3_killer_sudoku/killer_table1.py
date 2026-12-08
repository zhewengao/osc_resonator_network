"""Table I: the cages of the Killer Sudoku puzzles per difficulty and what the 45 rule derives from them.

Puzzles: the 20 per difficulty of results/killer_45_puzzles.json (the first ones of each difficulty on
dailykillersudoku.com, as in killer_45.py and Fig. 9(a)). Per puzzle: the number of cages, the mean cage size
(81 / cages), the cells the 45 rule decodes and the new cages it adds (killer_45.derive). Mean +- sample standard
deviation over the puzzles of a difficulty. Run from this folder:

  python killer_table1.py
"""
import json
import numpy as np
from killer_45 import derive
from killer_sudoku_init import load_puzzle

puzzles = json.load(open("results/killer_45_puzzles.json"))
print(f"{'Difficulty':>10} {'Cages':>12} {'Cage size':>13} {'Decoded cells':>14} {'New cages':>12}   puzzles")
for d, numbers in sorted(puzzles.items(), key=lambda x: int(x[0])):
    rows = []
    for k in numbers:
        sd = load_puzzle(k)
        decoded, extra = derive(sd)
        rows.append((len(sd.cages), 81 / len(sd.cages), len(decoded), len(extra)))
    m, s = np.mean(rows, axis=0), np.std(rows, axis=0, ddof=1)
    print(f"{d:>10} {m[0]:7.1f} ± {s[0]:.1f} {m[1]:7.2f} ± {s[1]:.2f} {m[2]:8.1f} ± {s[2]:.1f} {m[3]:6.1f} ± {s[3]:.1f}"
          f"   {len(numbers)}")
