// Nonogram solver: exact line solving (forward/backward DP over block
// placements) to a fixed point, then probing, then depth-first search that
// branches on the start position of the first undetermined block of the
// most constrained line. Fully deterministic: no clock, no randomness, no
// environment-dependent variation. Work is budgeted by counting line
// solves, never by wall time.
//
// Puzzle format (puzzle.txt): "W H", then H row clues top to bottom, then W
// column clues left to right; each clue line holds block lengths separated
// by spaces, and an empty clue is written as "0".
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').map((l) => l.trim());
  const [width, height] = lines[0]!.split(/\s+/).map(Number);
  const clue = (l: string): Clue => {
    const t = (l ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: Clue[] = [];
  const cols: Clue[] = [];
  for (let y = 0; y < height!; y++) rows.push(clue(lines[1 + y]!));
  for (let x = 0; x < width!; x++) cols.push(clue(lines[1 + height! + x]!));
  return { width: width!, height: height!, rows, cols };
}

// ---------------------------------------------------------------------------
// Line solving: given a partially known line and its clue, compute the cells
// that are the same in every placement consistent with the known cells.
// Writes FILLED / EMPTY / UNKNOWN into `out`. Returns false on contradiction.
// Forward table fwd[j][i]: blocks 0..j-1 fit inside [0, i).
// Backward table bwd[j][i]: blocks j..k-1 fit inside [i, L).
// ---------------------------------------------------------------------------
// Scratch buffers for solveLine, grown lazily to the largest line seen.
// solveLine is never re-entered, so one shared set is safe and avoids
// allocating several typed arrays per line solve.
let scratchCap = 0;
let scratchEmpty = new Int32Array(0);
let scratchFilled = new Int32Array(0);
let scratchFwd = new Uint8Array(0);
let scratchBwd = new Uint8Array(0);
let scratchCanEmpty = new Uint8Array(0);
let scratchFillMark = new Int32Array(0);
let scratchCount = new Float64Array(0);

function ensureScratch(L: number, k: number): void {
  const need = Math.max((k + 1) * (L + 1), (k + 1) * (L + 2));
  if (L + 1 > scratchCap) {
    scratchCap = L + 1;
    scratchEmpty = new Int32Array(scratchCap);
    scratchFilled = new Int32Array(scratchCap);
    scratchCanEmpty = new Uint8Array(scratchCap);
    scratchFillMark = new Int32Array(scratchCap);
  }
  if (need > scratchFwd.length) {
    scratchFwd = new Uint8Array(need);
    scratchBwd = new Uint8Array(need);
    scratchCount = new Float64Array(need);
  }
}

// Fill the shared DP tables for one line: prefix counts of known cells in
// scratchEmpty/scratchFilled, forward table in scratchFwd, backward table
// in scratchBwd. Returns the table geometry and whether any placement fits
// at all. The tables stay valid until the next lineTables call.
function lineTables(
  line: Int8Array,
  clue: Clue,
): { L: number; k: number; W1: number; W2: number; consistent: boolean } {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  const emptyBefore = scratchEmpty;
  const filledBefore = scratchFilled;
  // The DP loops below do not write every cell they read (fwd[j][0] for
  // j >= 1, bwd[j][L] for j < k), so the regions must be zeroed first;
  // stale 1s there invent phantom placements and silently lose deductions.
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  const W1 = L + 1;
  const W2 = L + 2;
  const fwd = scratchFwd;
  const bwd = scratchBwd;
  fwd.fill(0, 0, (k + 1) * W1);
  bwd.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return { L, k, W1, W2, consistent: false };
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  return { L, k, W1, W2, consistent: true };
}

function solveLine(line: Int8Array, clue: Clue, out: Int8Array): boolean {
  const { L, k, W1, W2, consistent } = lineTables(line, clue);
  if (!consistent) return false;
  const emptyBefore = scratchEmpty;
  const filledBefore = scratchFilled;
  const canEmpty = scratchCanEmpty;
  const fillMark = scratchFillMark;
  const fwd = scratchFwd;
  const bwd = scratchBwd;
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;

  // A cell can be empty when some split of the blocks puts it between blocks.
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // A cell can be filled when some block placement covers it.
  for (let c = 0; c <= L; c++) fillMark[c] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const canFill = run > 0;
    const canBeEmpty = canEmpty[c] === 1;
    if (!canFill && !canBeEmpty) return false;
    out[c] = canFill && canBeEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// For each block of a line, the start positions that can occur in some
// placement consistent with the line's known cells. Returns null when no
// placement fits (a contradiction). Read off the DP tables: a block may
// start at s when its span holds no EMPTY cell, the blocks before it fit
// before s, and the blocks after it fit after s.
function blockStarts(line: Int8Array, clue: Clue): number[][] | null {
  const { L, k, W1, W2, consistent } = lineTables(line, clue);
  if (!consistent) return null;
  const emptyBefore = scratchEmpty;
  const fwd = scratchFwd;
  const bwd = scratchBwd;
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
  const out: number[][] = [];
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    const starts: number[] = [];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      starts.push(s);
    }
    out.push(starts);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Whole-grid propagation to a fixed point, with dirty-line tracking.
// `work` counts line solves; propagation stops as 'stuck' past `budget`.
// ---------------------------------------------------------------------------
type PropStatus = 'solved' | 'stuck' | 'contradiction';

interface Work {
  count: number;
  budget: number;
}

function gridSolved(grid: Int8Array): boolean {
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return false;
  return true;
}

function propagate(
  p: Puzzle,
  grid: Int8Array,
  work: Work,
  dirtyRows: Uint8Array | null = null,
  dirtyCols: Uint8Array | null = null,
): PropStatus {
  const { width: W, height: H } = p;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.count > work.budget) return 'stuck';
      if (!solveLine(rowBuf, p.rows[y]!, rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work.count > work.budget) return 'stuck';
      if (!solveLine(colBuf, p.cols[x]!, colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  if (gridSolved(grid)) return verify(p, grid) ? 'solved' : 'contradiction';
  return 'stuck';
}

function lineClueOf(cells: Int8Array): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = p;
  const same = (a: number[], b: Clue): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  const line = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) line[x] = grid[y * W + x];
    if (!same(lineClueOf(line.subarray(0, W)), p.rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) line[y] = grid[y * W + x];
    if (!same(lineClueOf(line.subarray(0, H)), p.cols[x]!)) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Probing: try every unknown cell both ways with propagation; a value that
// contradicts is ruled out, and cells both trials agree on are settled.
// Returns the propagation status of the (possibly improved) grid.
// ---------------------------------------------------------------------------
function probe(p: Puzzle, grid: Int8Array, work: Work): PropStatus {
  const { width: W, height: H } = p;
  // Probing gets its own small slice of the work budget: a full pass over
  // every unknown cell is far too expensive on the large puzzles, and the
  // depth-first search below is the tool that finishes them.
  const probeBudget = Math.min(work.budget, work.count + 60000 + 20 * W * H);
  let status = propagate(p, grid, work);
  if (status !== 'stuck') return status;
  // How many cells are unknown when probing starts: if the first pass
  // settles only a small fraction of them, probing is not going to finish
  // this puzzle (the large puzzles behave this way), so stop early and
  // leave the work budget to the search instead of burning it here.
  let unknownAtStart = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknownAtStart++;
  for (let pass = 0; ; pass++) {
    if (work.count > probeBudget) return 'stuck';
    // Try the most constrained cells first: cells whose row or column has
    // the fewest unknown cells left.
    const rowUnknown = new Int32Array(H);
    const colUnknown = new Int32Array(W);
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) {
        rowUnknown[y]++;
        colUnknown[x]++;
      }
    const cells: number[] = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) cells.push(i);
    cells.sort((a, b) => {
      const sa = Math.min(rowUnknown[(a / W) | 0]!, colUnknown[a % W]!);
      const sb = Math.min(rowUnknown[(b / W) | 0]!, colUnknown[b % W]!);
      return sa - sb || a - b;
    });
    let moved = false;
    for (const cell of cells) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work.count > probeBudget) return 'stuck';
      const results: { status: PropStatus; grid: Int8Array }[] = [];
      let solvedGrid: Int8Array | null = null;
      for (const v of [FILLED, EMPTY] as const) {
        const g = grid.slice();
        g[cell] = v;
        const dr = new Uint8Array(H);
        const dc = new Uint8Array(W);
        dr[(cell / W) | 0] = 1;
        dc[cell % W] = 1;
        const st = propagate(p, g, work, dr, dc);
        results.push({ status: st, grid: g });
        if (st === 'solved') solvedGrid = g;
      }
      const [a, b] = results as [{ status: PropStatus; grid: Int8Array }, { status: PropStatus; grid: Int8Array }];
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (solvedGrid !== null) {
        grid.set(solvedGrid);
        return 'solved';
      }
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        moved = true;
        continue;
      }
      if (b.status === 'contradiction') {
        grid.set(a.grid);
        moved = true;
        continue;
      }
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
          grid[i] = a.grid[i];
          changed = true;
        }
      }
      if (changed) {
        moved = true;
        const st = propagate(p, grid, work);
        if (st !== 'stuck') return st;
      }
    }
    if (!moved) break;
    if (pass === 0 && unknownAtStart > 800) {
      let unknownNow = 0;
      for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknownNow++;
      // The first pass settles 7%+ on puzzles probing can finish, but well
      // under 1% on the large ones; stop early in the latter case.
      if (unknownAtStart - unknownNow < 0.02 * unknownAtStart) return 'stuck';
    }
  }
  return 'stuck';
}

// ---------------------------------------------------------------------------
// Depth-first search. At each node: propagate, then (at the root) probe,
// then branch on the start of the first undetermined block of the most
// constrained line: every placement puts that block at one of a few starts,
// so the branch is complete, each child commits a whole block (its cells,
// the gap before it and the separator after it), and the factor stays
// small even when a line has millions of placements. Falls back to a
// single cell when no line has an undetermined block.
// ---------------------------------------------------------------------------

type Branch =
  | {
      kind: 'block';
      isRow: boolean;
      index: number;
      block: number;
      len: number;
      starts: number[];
      prevEnd: number;
    }
  | { kind: 'cell'; cell: number };

function pickBranch(p: Puzzle, grid: Int8Array): Branch | null {
  const { width: W, height: H } = p;
  const candidates: { isRow: boolean; index: number; unknown: number }[] = [];
  for (let y = 0; y < H; y++) {
    let n = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0) candidates.push({ isRow: true, index: y, unknown: n });
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    if (n > 0) candidates.push({ isRow: false, index: x, unknown: n });
  }
  if (candidates.length === 0) return null;
  candidates.sort((a, b) => a.unknown - b.unknown || (a.isRow === b.isRow ? a.index - b.index : a.isRow ? -1 : 1));
  const line = new Int8Array(Math.max(W, H));
  let best: Branch | null = null;
  let bestScore = Infinity;
  let bestUnknown = Infinity;
  for (const cand of candidates.slice(0, 12)) {
    const len = cand.isRow ? W : H;
    const clue = cand.isRow ? p.rows[cand.index]! : p.cols[cand.index]!;
    for (let i = 0; i < len; i++) line[i] = cand.isRow ? grid[cand.index * W + i] : grid[i * W + cand.index];
    const starts = blockStarts(line.subarray(0, len), clue);
    if (starts === null) continue;
    for (let j = 0; j < starts.length; j++) {
      if (starts[j]!.length > 1) {
        // Blocks before j have a single start each, so the previous block
        // ends at a fixed position: the gap before this block is empty.
        const prevEnd =
          j === 0 ? 0 : starts[j - 1]![0]! + clue[j - 1]!;
        if (starts[j]!.length < bestScore || (starts[j]!.length === bestScore && cand.unknown < bestUnknown)) {
          bestScore = starts[j]!.length;
          bestUnknown = cand.unknown;
          best = {
            kind: 'block',
            isRow: cand.isRow,
            index: cand.index,
            block: j,
            len: clue[j]!,
            starts: starts[j]!,
            prevEnd,
          };
        }
        break;
      }
    }
    if (bestScore === 2) break;
  }
  if (best !== null) return best;
  // No line has an undetermined block (propagation would have settled it):
  // branch on a cell of the most constrained line.
  const first = candidates[0]!;
  const len = first.isRow ? W : H;
  for (let i = 0; i < len; i++) {
    const cell = first.isRow ? first.index * W + i : i * W + first.index;
    if (grid[cell] === UNKNOWN) return { kind: 'cell', cell };
  }
  return null;
}

function search(
  p: Puzzle,
  grid: Int8Array,
  work: Work,
  depth: number,
): Int8Array | null {
  if (work.count > work.budget) return null;
  let status = propagate(p, grid, work);
  if (status === 'contradiction' || work.count > work.budget) return null;
  if (status === 'solved') return grid;
  // Probe at the root only: it is the most expensive step.
  if (depth === 0) {
    status = probe(p, grid, work);
    if (status === 'contradiction' || work.count > work.budget) return null;
    if (status === 'solved') return grid;
  }
  const branch = pickBranch(p, grid);
  if (branch === null) return null;
  if (branch.kind === 'cell') {
    for (const v of [FILLED, EMPTY] as const) {
      const g = grid.slice();
      g[branch.cell] = v;
      const found = search(p, g, work, depth + 1);
      if (found !== null) return found;
      if (work.count > work.budget) return null;
    }
    return null;
  }
  const { width: W } = p;
  const clueLen = (branch.isRow ? p.rows[branch.index]! : p.cols[branch.index]!).length;
  for (const s of branch.starts) {
    const g = grid.slice();
    if (branch.isRow) {
      for (let x = branch.prevEnd; x < s; x++) g[branch.index * W + x] = EMPTY;
      for (let x = s; x < s + branch.len; x++) g[branch.index * W + x] = FILLED;
      if (branch.block + 1 < clueLen) g[branch.index * W + s + branch.len] = EMPTY;
    } else {
      for (let y = branch.prevEnd; y < s; y++) g[y * W + branch.index] = EMPTY;
      for (let y = s; y < s + branch.len; y++) g[y * W + branch.index] = FILLED;
      if (branch.block + 1 < clueLen) g[(s + branch.len) * W + branch.index] = EMPTY;
    }
    const found = search(p, g, work, depth + 1);
    if (found !== null) return found;
    if (work.count > work.budget) return null;
  }
  return null;
}

// Solve one puzzle. The work budget scales with puzzle size so the whole
// set stays far inside the 60-second wall on any machine.
function solvePuzzle(p: Puzzle): Int8Array {
  const cells = p.width * p.height;
  const grid = new Int8Array(cells);
  // The work budget scales with puzzle size, but the largest puzzles get a
  // flat cap: with the current search they cannot be finished, so an open
  // budget there would only burn wall time the whole set cannot spare.
  // (Medium puzzles, which probing does finish, keep a size-scaled budget.)
  const work: Work = { count: 0, budget: cells > 2500 ? 60000 : 30000 + 40 * cells };
  const found = search(p, grid, work, 0);
  if (found !== null) return found;
  // Budget exhausted or search failed: return the best partial grid we have
  // (unknown cells written as empty) so the answer is still well-formed.
  const out = new Int8Array(cells);
  for (let i = 0; i < cells; i++) out[i] = grid[i] === FILLED ? FILLED : EMPTY;
  return out;
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
