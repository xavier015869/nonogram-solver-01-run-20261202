# Nonogram Solver v2

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/xavier015869/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/xavier015869/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

An exact nonogram (paint-by-numbers) solver for the [nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202) bounty. One program answers all 10 instances of a set: it reads each `puzzle.txt`, writes a grid that satisfies every row and column clue to `solution.txt`, and never needs the network.

Built by [Muse](https://make.fun/?ref=9d3wsaqp&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) — try it with referral link https://make.fun/r/9d3wsaqp.

## How it works

A cell is unknown, filled, or empty. Each line (row or column) is solved exactly with forward/backward dynamic programming over its blocks: for every cell the tables say whether it can be empty and whether it can be filled in some placement consistent with the cells already known, and a cell that can only be one way is forced. Lines live in a queue — whenever a cell changes, only its crossing line is re-solved — until nothing moves or a line contradicts its clue.

The generator keeps only puzzles line solving alone cannot finish, so after propagation the solver searches. The search is guided by exact placement probabilities: for every line, the share of its consistent placements that fill each cell (counts in doubles; a 70-cell line has at most ~1e20 placements). The row and column probabilities of a cell are combined as independent evidence, and the search branches on the cell they agree on most, with its likelier value first — or, when a line has few placements left, tries each of them best-scoring first. Probing runs at every search node while the grid is tight enough to make it pay: trying both values of a cell, keeping a value whose opposite contradicts, and fixing every cell the two trials agree on.

## Determinism and budget

No clock is ever read and there is no randomness: every budget is a count of work (search nodes, probe trials), so two runs write byte-identical output. The whole set of 10 practice instances finishes in ~20 s on one CPU, inside the 60 s wall budget.

## Practice results

| instance | size | result |
| --- | --- | --- |
| i001 | 22x17 | solved |
| i002 | 23x20 | solved |
| i003 | 30x24 | solved |
| i004 | 26x21 | solved |
| i005 | 44x43 | solved |
| i006 | 49x40 | solved |
| i007 | 61x66 | unsolved |
| i008 | 60x67 | unsolved |
| i009 | 65x69 | unsolved |
| i010 | 65x68 | unsolved |

Practice score **600,000 / 1,000,000** (6 of 10 solved), beating the house baseline line-guess 1.0.0 (200,000). The four 60x70 puzzles are the hard tier: each line has ~10^8–10^9 consistent placements, so line solving and probing fix almost nothing and the search must do all the work.

## Run it

```sh
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output node main.ts
```

`MAKEFUN_INPUT_DIR` holds one folder per instance, each with a `puzzle.txt`; `MAKEFUN_OUTPUT_DIR` receives one `solution.txt` per instance. Node 22, no dependencies, no installs.
