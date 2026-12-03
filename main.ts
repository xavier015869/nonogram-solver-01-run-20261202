// Nonogram solver v2 — exact line solving by dynamic programming, propagation to a
// fixed point, probing, and probability-guided depth-first search.
// Written from the kit contract only (puzzle.txt form, 60 s wall for the whole set of
// 10 instances, deterministic output). No clock is ever read: every budget is a count
// of work, so two runs write the same bytes.
//
// How it works
// ------------
// A grid cell is 0 unknown, 1 filled, 2 empty. A line (one row or column) is solved
// exactly: forward and backward tables over its blocks tell, for every cell, whether
// it can be empty and whether it can be filled in some placement consistent with the
// cells already known. A cell that can only be one way is forced. Lines are kept in
// a queue; whenever a cell changes, its crossing line is re-solved, until nothing
// moves or a line contradicts its clue. After a change only the lines it touches
// are re-solved, so propagation stays cheap.
//
// Puzzles the generator keeps are exactly the ones line solving alone cannot finish,
// so after propagation the solver searches. The search is guided by exact placement
// probabilities: for every line, the share of its consistent placements that fill
// each cell (counts in doubles; a 70-cell line has at most ~1e20 placements, far
// below the double range). The row and column probabilities of a cell are combined
// as independent evidence, and the search branches on the cell they agree on most,
// with its likelier value first — or, when a line has few placements left, tries
// each of them best-scoring first. Probing runs at every search node while the
// grid is tight enough to make it pay: trying both values of a cell and keeping
// a value whose opposite contradicts, plus every cell the two trials agree on.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budgets (counts, never the clock). Small instances solve with almost no
// search, so the shared budget is what the big 60x70 puzzles get to spend.
const NODE_BUDGET_TOTAL = 6000;
const NODE_BUDGET_PER_INSTANCE = 1000;
const PROBE_BUDGET_TOTAL = 150000;
const PROBE_BUDGET_PER_INSTANCE = 30000;
const PLACEMENT_ENUM_MAX = 24; // enumerate a line's placements only up to this many
// Probing only pays when the grid is already fairly constrained (i005/i006
// roots sit under this; the big loose puzzles do not, and probing there
// burns the budget fixing nothing). Above it, DFS branches on probabilities.
const PROBE_UNKNOWN_THRESHOLD = 2500;

let nodesUsed = 0;
let probeUsed = 0;

interface Puzzle {
  w: number;
  h: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0]!.trim().split(/\s+/);
  const w = Number(parts[0]);
  const h = Number(parts[1]);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + h).map(clue);
  const cols = lines.slice(1 + h, 1 + h + w).map(clue);
  return { w, h, rows, cols };
}

// ---- scratch buffers (single-threaded; line routines are never re-entered) ----
const MAXN = 72;
const MAXK = 40;
const pref = new Uint8Array((MAXN + 1) * (MAXK + 1));
const suff = new Uint8Array((MAXN + 1) * (MAXK + 1));
const fillBad = new Int32Array(MAXN + 1);
const diffA = new Int32Array(MAXN + 1);
const lineBuf = new Int8Array(MAXN);
const outBuf = new Int8Array(MAXN);

// ---- probability machinery: exact placement counts in doubles ----
// Counts here stay far below 2^1024 (a 70-cell line has at most ~1e20
// placements), so doubles hold them exactly enough for probabilities.
const cntPrefD = new Float64Array((MAXN + 1) * (MAXK + 1));
const cntSuffD = new Float64Array((MAXN + 1) * (MAXK + 1));
const probTmp = new Float64Array(MAXN);
const rowProb = new Float64Array(MAXN * MAXN);
const colProb = new Float64Array(MAXN * MAXN);
const lineTotal = new Float64Array(MAXN * 2);

// Per-cell P(filled) for one line, from exact placement counts. out[c] is the
// share of the line's consistent placements in which cell c is filled.
// Returns the total number of consistent placements (0 = contradiction).
function lineProbs(cells: Int8Array, n: number, clue: number[], out: Float64Array): number {
  const k = clue.length;
  const stride = k + 1;
  fillBad[0] = 0;
  for (let i = 0; i < n; i++) fillBad[i + 1] = fillBad[i] + (cells[i] === 2 ? 1 : 0);
  for (let j = 0; j <= k; j++) cntPrefD[j] = j === 0 ? 1 : 0;
  for (let i = 1; i <= n; i++) {
    const base = i * stride;
    const prev = (i - 1) * stride;
    cntPrefD[base] = cells[i - 1] !== 1 ? cntPrefD[prev] : 0;
    for (let j = 1; j <= k; j++) {
      let v = cells[i - 1] !== 1 ? cntPrefD[prev + j] : 0;
      const L = clue[j - 1]!;
      if (i >= L && fillBad[i] - fillBad[i - L] === 0) {
        const m = i - L;
        if (m === 0 || cells[m - 1] !== 1) v += cntPrefD[(m === 0 ? 0 : m - 1) * stride + j - 1];
      }
      cntPrefD[base + j] = v;
    }
  }
  const total = cntPrefD[n * stride + k];
  if (total === 0) return 0;
  for (let j = 0; j <= k; j++) cntSuffD[n * stride + j] = j === k ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * stride;
    const next = (i + 1) * stride;
    cntSuffD[base + k] = cells[i] !== 1 ? cntSuffD[next + k] : 0;
    for (let j = k - 1; j >= 0; j--) {
      let v = cells[i] !== 1 ? cntSuffD[next + j] : 0;
      const L = clue[j]!;
      if (i + L <= n && fillBad[i + L] - fillBad[i] === 0) {
        const a = i + L;
        if (a === n || cells[a] !== 1) v += cntSuffD[(a === n ? n : a + 1) * stride + j + 1];
      }
      cntSuffD[base + j] = v;
    }
  }
  for (let c = 0; c < n; c++) out[c] = 0;
  for (let j = 0; j < k; j++) {
    const L = clue[j]!;
    for (let s = 0; s + L <= n; s++) {
      if (fillBad[s + L] - fillBad[s] !== 0) continue;
      if (s > 0 && cells[s - 1] === 1) continue;
      if (s + L < n && cells[s + L] === 1) continue;
      const before = s === 0 ? (j === 0 ? 1 : 0) : cntPrefD[(s - 1) * stride + j];
      if (before === 0) continue;
      const after = s + L === n ? (j + 1 === k ? 1 : 0) : cntSuffD[(s + L + 1) * stride + j + 1];
      if (after === 0) continue;
      const wgt = (before * after) / total;
      for (let c = s; c < s + L; c++) out[c] += wgt;
    }
  }
  return total;
}

// Score one placement of a line by how well its cells agree with the crossing
// lines' probabilities (sum of log probabilities). rowProb/colProb are indexed
// by cell (y * w + x); line is a row index (< h) or a column line (h + x).
function scorePlacement(p: Int8Array, n: number, isRow: boolean, line: number, w: number, h: number): number {
  let s = 0;
  for (let i = 0; i < n; i++) {
    const idx = isRow ? line * w + i : i * w + (line - h);
    const prob = isRow ? colProb[idx]! : rowProb[idx]!;
    const q = p[i] === 1 ? prob : 1 - prob;
    s += Math.log(q < 1e-9 ? 1e-9 : q);
  }
  return s;
}

// Fill the forward/backward feasibility tables for one line.
// pref[i][j]: the first j blocks fit in the first i cells (cells 0..i-1).
// suff[i][j]: blocks j..k-1 fit in cells i..n-1.
// Also fills fillBad/emptyBad prefix sums of cells that cannot be filled / emptied.
function computePrefSuff(cells: Int8Array, n: number, clue: number[]): boolean {
  const k = clue.length;
  const stride = k + 1;
  fillBad[0] = 0;
  for (let i = 0; i < n; i++) {
    fillBad[i + 1] = fillBad[i] + (cells[i] === 2 ? 1 : 0);
  }
  const allFill = (a: number, b: number): boolean => fillBad[b] - fillBad[a] === 0;
  for (let j = 0; j <= k; j++) pref[j] = j === 0 ? 1 : 0;
  for (let i = 1; i <= n; i++) {
    const base = i * stride;
    const prev = (i - 1) * stride;
    pref[base] = pref[prev] && cells[i - 1] !== 1 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      let v = 0;
      if (cells[i - 1] !== 1 && pref[prev + j]) {
        v = 1;
      } else {
        const L = clue[j - 1]!;
        if (i >= L && allFill(i - L, i)) {
          const m = i - L;
          if ((m === 0 || cells[m - 1] !== 1) && pref[(m === 0 ? 0 : m - 1) * stride + j - 1]) v = 1;
        }
      }
      pref[base + j] = v;
    }
  }
  if (!pref[n * stride + k]) return false;
  for (let j = 0; j <= k; j++) suff[n * stride + j] = j === k ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * stride;
    const next = (i + 1) * stride;
    suff[base + k] = suff[next + k] && cells[i] !== 1 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      let v = 0;
      if (cells[i] !== 1 && suff[next + j]) {
        v = 1;
      } else {
        const L = clue[j]!;
        if (i + L <= n && allFill(i, i + L)) {
          const a = i + L;
          if ((a === n || cells[a] !== 1) && suff[(a === n ? n : a + 1) * stride + j + 1]) v = 1;
        }
      }
      suff[base + j] = v;
    }
  }
  return true;
}

// Solve one line exactly. cells: length n, 0 unknown / 1 filled / 2 empty.
// out: length n, forced values (0 = still unknown). Returns false on contradiction.
function solveLine(cells: Int8Array, n: number, clue: number[], out: Int8Array): boolean {
  const k = clue.length;
  const stride = k + 1;
  if (!computePrefSuff(cells, n, clue)) return false;
  for (let i = 0; i <= n; i++) diffA[i] = 0;
  // Mark every cell some consistent placement fills, with a difference array.
  for (let j = 0; j < k; j++) {
    const L = clue[j]!;
    for (let s = 0; s + L <= n; s++) {
      if (fillBad[s + L] - fillBad[s] !== 0) continue;
      if (s > 0 && cells[s - 1] === 1) continue;
      if (s + L < n && cells[s + L] === 1) continue;
      if (!pref[(s === 0 ? 0 : s - 1) * stride + j]) continue;
      if (!suff[(s + L === n ? n : s + L + 1) * stride + j + 1]) continue;
      diffA[s]++;
      diffA[s + L]--;
    }
  }
  let run = 0;
  for (let c = 0; c < n; c++) {
    run += diffA[c];
    const fillable = run > 0;
    let empty = false;
    for (let j = 0; j <= k; j++) {
      if (pref[c * stride + j] && suff[(c + 1) * stride + j]) {
        empty = true;
        break;
      }
    }
    if (!fillable && !empty) return false;
    if (cells[c] === 0) {
      if (!empty) out[c] = 1;
      else if (!fillable) out[c] = 2;
      else out[c] = 0;
    } else {
      out[c] = 0;
    }
  }
  return true;
}

// Enumerate every consistent placement of one line (caller guarantees the count
// is small). Each placement is a full line state: 1 filled, 2 empty.
function enumeratePlacements(cells: Int8Array, n: number, clue: number[], limit: number): Int8Array[] {
  const k = clue.length;
  computePrefSuff(cells, n, clue);
  const stride = k + 1;
  const out: Int8Array[] = [];
  const cur = new Int8Array(n).fill(2);
  const minLen = new Int32Array(k + 1);
  for (let j = k - 1; j >= 0; j--) minLen[j] = minLen[j + 1] + clue[j]! + (j + 1 < k ? 1 : 0);
  const walk = (pos: number, j: number): void => {
    if (out.length >= limit) return;
    if (j === k) {
      for (let i = pos; i < n; i++) if (cells[i] === 1) return;
      out.push(cur.slice());
      return;
    }
    // The cell just before pos is the mandatory separator after the previous
    // block; it must be empty-able.
    if (pos > 0 && cells[pos - 1] === 1) return;
    const L = clue[j]!;
    for (let s = pos; s + minLen[j] <= n; s++) {
      let gapOk = true;
      for (let i = pos; i < s; i++) {
        if (cells[i] === 1) {
          gapOk = false;
          break;
        }
      }
      if (!gapOk) break;
      let blockOk = true;
      for (let i = s; i < s + L; i++) {
        if (cells[i] === 2) {
          blockOk = false;
          break;
        }
      }
      if (!blockOk) continue;
      const a = s + L;
      if (a < n && cells[a] === 1) continue;
      if (!suff[(a === n ? n : a + 1) * stride + j + 1]) continue;
      for (let i = s; i < s + L; i++) cur[i] = 1;
      walk(a + 1, j + 1);
      for (let i = s; i < s + L; i++) cur[i] = 2;
      if (out.length >= limit) return;
    }
  };
  walk(0, 0);
  return out;
}

// Gather one line's cells into lineBuf. Lines 0..h-1 are rows, h..h+w-1 are columns.
function gatherLine(grid: Int8Array, w: number, h: number, line: number): number {
  const isRow = line < h;
  const n = isRow ? w : h;
  if (isRow) {
    const base = line * w;
    for (let i = 0; i < n; i++) lineBuf[i] = grid[base + i]!;
  } else {
    const x = line - h;
    for (let i = 0; i < n; i++) lineBuf[i] = grid[i * w + x]!;
  }
  return n;
}

// Line solving to a fixed point. Returns false on contradiction.
// seeds: lines to start from. With no seeds every line is solved (the initial
// pass); after a single line or cell changes, only that line and the lines its
// cells cross can move, so callers pass just those and the work stays small.
const lastChanged: number[] = []; // cells the last propagate() call fixed

function propagate(
  grid: Int8Array,
  w: number,
  h: number,
  rows: number[][],
  cols: number[][],
  seeds?: number[],
): boolean {
  lastChanged.length = 0;
  const nLines = h + w;
  const inQ = new Uint8Array(nLines);
  const queue: number[] = [];
  const initial = seeds ?? Array.from({ length: nLines }, (_, l) => l);
  for (const l of initial) {
    if (!inQ[l]) {
      queue.push(l);
      inQ[l] = 1;
    }
  }
  let head = 0;
  while (head < queue.length) {
    const line = queue[head++]!;
    inQ[line] = 0;
    const isRow = line < h;
    const n = gatherLine(grid, w, h, line);
    const clue = isRow ? rows[line]! : cols[line - h]!;
    if (!solveLine(lineBuf, n, clue, outBuf)) return false;
    for (let i = 0; i < n; i++) {
      const v = outBuf[i]!;
      if (v === 0) continue;
      const idx = isRow ? line * w + i : i * w + (line - h);
      if (grid[idx] === 0) {
        grid[idx] = v;
        lastChanged.push(idx);
        const cross = isRow ? h + i : i;
        if (!inQ[cross]) {
          inQ[cross] = 1;
          queue.push(cross);
        }
      }
    }
  }
  return true;
}

function isSolved(grid: Int8Array): boolean {
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) return false;
  return true;
}

// Probing: for each unknown cell, try both values with propagation. A value
// that contradicts is ruled out and the cell is fixed to the other; when both
// values survive, every cell the two trials agree on is fixed too (it holds
// whatever the probed cell turns out to be). Repeats until a full scan fixes
// nothing. budget.n counts trial propagations, so the work stays bounded and
// deterministic. Returns false if the grid contradicts itself.
function probe(
  grid: Int8Array,
  w: number,
  h: number,
  rows: number[][],
  cols: number[][],
  budget: { n: number },
): boolean {
  const mark = new Uint8Array(w * h);
  let changed = true;
  while (changed) {
    changed = false;
    for (let y = 0; y < h && budget.n > 0; y++) {
      for (let x = 0; x < w && budget.n > 0; x++) {
        const idx = y * w + x;
        if (grid[idx] !== 0) continue;
        budget.n--;
        const g2 = grid.slice();
        g2[idx] = 1;
        const ok2 = propagate(g2, w, h, rows, cols, [y, h + x]);
        const changed2 = lastChanged.slice();
        if (!ok2) {
          grid[idx] = 2;
          if (!propagate(grid, w, h, rows, cols, [y, h + x])) return false;
          changed = true;
          continue;
        }
        if (budget.n <= 0) return true;
        budget.n--;
        const g3 = grid.slice();
        g3[idx] = 2;
        const ok3 = propagate(g3, w, h, rows, cols, [y, h + x]);
        const changed3 = lastChanged.slice();
        if (!ok3) {
          grid[idx] = 1;
          if (!propagate(grid, w, h, rows, cols, [y, h + x])) return false;
          changed = true;
          continue;
        }
        // Both values survive: fix every cell the two trials agree on.
        for (const c of changed3) mark[c] = 1;
        const seeds: number[] = [];
        let fixed = 0;
        for (const c of changed2) {
          if (mark[c] === 1 && g2[c] === g3[c]) {
            grid[c] = g2[c]!;
            fixed++;
            seeds.push(Math.floor(c / w), h + (c % w));
          }
        }
        for (const c of changed3) mark[c] = 0;
        if (fixed > 0) {
          if (!propagate(grid, w, h, rows, cols, seeds)) return false;
          changed = true;
        }
      }
    }
  }
  return true;
}

// Depth-first search. grid is already propagated on entry. On success the
// solution is written back into grid. budget.n is the nodes this call may spend.
// Branching is guided by exact placement probabilities: the line with the
// fewest placements is tried placement by placement (best-scoring first), and
// otherwise the cell the row and column probabilities agree on most is tried
// with its likelier value first.
function dfs(
  grid: Int8Array,
  w: number,
  h: number,
  rows: number[][],
  cols: number[][],
  budget: { n: number },
  probeBudget: { n: number },
): boolean {
  // Settle the node: when the grid is tight enough, probing (with the
  // both-trials-agree rule) fixes cells and prunes the tree far more than
  // line solving alone. On a loose grid it fixes nothing, so skip it there.
  let unknowns = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === 0) unknowns++;
  if (unknowns <= PROBE_UNKNOWN_THRESHOLD) {
    if (!probe(grid, w, h, rows, cols, probeBudget)) return false;
    if (isSolved(grid)) return true;
  }
  if (budget.n <= 0) return false;
  budget.n--;
  nodesUsed++;
  // Probability pass over every line.
  let bestLine = -1;
  let bestLineTotal = Infinity;
  for (let line = 0; line < h + w; line++) {
    const n = gatherLine(grid, w, h, line);
    const isRow = line < h;
    const clue = isRow ? rows[line]! : cols[line - h]!;
    const total = lineProbs(lineBuf, n, clue, probTmp);
    if (total === 0) return false;
    lineTotal[line] = total;
    for (let i = 0; i < n; i++) {
      if (isRow) rowProb[line * w + i] = probTmp[i]!;
      else colProb[i * w + (line - h)] = probTmp[i]!;
    }
    if (total > 1 && total < bestLineTotal) {
      bestLineTotal = total;
      bestLine = line;
    }
  }
  if (bestLine !== -1 && bestLineTotal <= PLACEMENT_ENUM_MAX) {
    const isRow = bestLine < h;
    const n = gatherLine(grid, w, h, bestLine);
    const clue = isRow ? rows[bestLine]! : cols[bestLine - h]!;
    const placements = enumeratePlacements(lineBuf, n, clue, PLACEMENT_ENUM_MAX);
    const scored = placements.map((p) => ({ p, s: scorePlacement(p, n, isRow, bestLine, w, h) }));
    scored.sort((a, b) => b.s - a.s);
    for (const { p } of scored) {
      const g2 = grid.slice();
      for (let i = 0; i < n; i++) {
        const idx = isRow ? bestLine * w + i : i * w + (bestLine - h);
        g2[idx] = p[i]!;
      }
      if (!propagate(g2, w, h, rows, cols, [bestLine])) continue;
      if (dfs(g2, w, h, rows, cols, budget, probeBudget)) {
        grid.set(g2);
        return true;
      }
      if (budget.n <= 0) return false;
    }
    return false;
  }
  // Otherwise branch on the unknown cell the row and column probabilities
  // agree on most, with its likelier value first.
  let bestIdx = -1;
  let bestConf = -1;
  let bestVal = 1;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      if (grid[idx] !== 0) continue;
      const pr = rowProb[idx]!;
      const pc = colProb[idx]!;
      const denom = pr * pc + (1 - pr) * (1 - pc);
      const p = denom === 0 ? 0.5 : (pr * pc) / denom;
      const conf = Math.max(p, 1 - p);
      if (conf > bestConf) {
        bestConf = conf;
        bestIdx = idx;
        bestVal = p >= 0.5 ? 1 : 2;
      }
    }
  }
  if (bestIdx === -1) return false;
  const by = Math.floor(bestIdx / w);
  const bx = bestIdx % w;
  for (const v of [bestVal, 3 - bestVal]) {
    const g2 = grid.slice();
    g2[bestIdx] = v;
    if (!propagate(g2, w, h, rows, cols, [by, h + bx])) continue;
    if (dfs(g2, w, h, rows, cols, budget, probeBudget)) {
      grid.set(g2);
      return true;
    }
    if (budget.n <= 0) return false;
  }
  return false;
}

function solveInstance(p: Puzzle): Int8Array {
  const grid = new Int8Array(p.w * p.h);
  if (propagate(grid, p.w, p.h, p.rows, p.cols)) {
    if (!isSolved(grid)) {
      const perInstance = Math.min(NODE_BUDGET_PER_INSTANCE, NODE_BUDGET_TOTAL - nodesUsed);
      const probePerInstance = Math.min(PROBE_BUDGET_PER_INSTANCE, PROBE_BUDGET_TOTAL - probeUsed);
      const probeBudget = { n: Math.max(0, probePerInstance) };
      if (perInstance > 0) {
        dfs(grid, p.w, p.h, p.rows, p.cols, { n: perInstance }, probeBudget);
      }
      probeUsed += probePerInstance - probeBudget.n;
    }
  }
  return grid;
}

function main(): void {
  const ids = readdirSync(IN_DIR).sort();
  for (const id of ids) {
    const text = readFileSync(join(IN_DIR, id, 'puzzle.txt'), 'utf8');
    const p = parsePuzzle(text);
    const grid = solveInstance(p);
    const lines: string[] = [];
    for (let y = 0; y < p.h; y++) {
      let row = '';
      for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] === 1 ? '#' : '.';
      lines.push(row);
    }
    mkdirSync(join(OUT_DIR, id), { recursive: true });
    writeFileSync(join(OUT_DIR, id, 'solution.txt'), lines.join('\n') + '\n');
  }
}

main();
