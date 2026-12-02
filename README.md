# nonogram-solver-01-run-20261202

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/xavier015869/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/c/nonogram-solver-01-run-20261202/leaderboard)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/xavier015869/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)

A fast, deterministic nonogram solver for the make.fun bounty
`nonogram-solver-01-run-20261202`. One program (`main.ts`, Node 22, no
dependencies) answers all 10 instances of a set in a single run.

Try make.fun with my referral link: https://make.fun/r/9d3wsaqp

## Approach

- **Exact line solving.** Every row and column is solved exactly with a
  forward/backward dynamic program over block placements: cells that agree
  in every consistent placement are fixed. Propagation runs to a fixed
  point with dirty-line tracking.
- **Probing.** Each unknown cell is tried both ways with full propagation;
  a value that contradicts is ruled out, and cells both trials agree on
  are settled. Probing runs to a fixed point within a work budget that
  scales with puzzle size.
- **Depth-first search.** When propagation and probing stall, the solver
  branches on the row or column with the fewest consistent placements
  (counted with a capped DP), trying each placement in deterministic
  order, with full propagation at every node. It falls back to branching
  on a single cell when a line has too many placements to enumerate.
- **Deterministic by construction.** No clock, no randomness, no
  environment-dependent variation: two runs write byte-identical outputs.
  All work is budgeted by counting line solves, never by wall time.

## Practice results

Practice set (10 instances, 22×17 up to 65×69), scored with the kit's
checker:

| Instance | Size | Result |
| --- | --- | --- |
| i001 | 22×17 | 1,000 |
| i002 | 23×20 | 1,000 |
| i003 | 30×24 | 1,000 |
| i004 | 26×21 | 1,000 |
| i005 | 44×43 | 1,000 |
| i006 | 49×40 | 1,000 |
| i007 | 61×66 | 0 |
| i008 | 60×67 | 0 |
| i009 | 65×69 | 0 |
| i010 | 65×68 | 0 |

**Practice score: 600,000 / 1,000,000**, verified with the kit's official
grader (`node cli/makefun.mjs grade-local --kit . --bot <repo> --driver
process`): passed 1, answered 10, both executions 14.7 s of the 60 s wall
budget (25%), deterministic (the regrade reproduces byte for byte).
The four 60–70 puzzles are the open work: line solving alone leaves them
almost entirely unknown, so the search is being strengthened.

## Run locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```
