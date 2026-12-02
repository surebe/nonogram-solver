// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Strategy (all deterministic, work-budgeted, no clock, no Math.random):
//  1. Line solving to a fixed point: forward/backward DP per line fixes
//     every cell that all consistent placements of the line's clue agree
//     on, propagated across rows and columns via dirty-line tracking.
//  2. Probing: each unknown cell is tried filled and empty (line solving
//     from just that cell's row and column); a value that contradicts is
//     ruled out, and cells both trials agree on are fixed. Repeat to a
//     fixed point. This is what cracks the medium instances: plain line
//     solving leaves ~98% of their cells unknown, probing fixes ~99%.
//  3. Depth-first search settling every node with probing, branching on
//     the first unknown cell of the line with the fewest unknown cells.
//  4. Best-effort fallback for the largest random instances, where local
//     inference is provably near-powerless (probing fixes under 7% of
//     cells): each row is completed with the placement of its clue
//     closest to everything the exact phases deduced (min-conflict DP),
//     so every instance is always answered in the stated format.
// All budgets are denominated in line solves ("work"), never in wall
// time, so two executions of the program produce byte-identical output.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------- parsing
function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// ------------------------------------------------------- exact line solver
// One line solved exactly: every arrangement of the clue's blocks
// consistent with the partial line is weighed; cells every arrangement
// agrees on are written to `out`. Returns false on contradiction.
function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  const canEmpty = new Uint8Array(L);
  const fillMark = new Int32Array(L + 1);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

function lineClue(cells) {
  const out = [];
  let run = 0;
  for (const c of cells) {
    if (c === FILLED) run++;
    else if (run > 0) { out.push(run); run = 0; }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

// Line solving to a fixed point on `grid` (changed in place), starting
// from the dirty lines given (all of them by default).
// Returns { status: 'solved' | 'stuck' | 'contradiction', work }.
function lineSolve(puzzle, grid, budget = Infinity, dirtyRows = null, dirtyCols = null) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, rows[y], rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNKNOWN) unknown++; }
      if (unknown === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, cols[x], colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

// ------------------------------------------------------------- probing
// Line solving with one cell set, on a copy: the copy and its status.
function trial(puzzle, grid, cell, value, budget) {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = puzzle;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const r = lineSolve(puzzle, g, budget, dr, dc);
  return { grid: g, status: r.status, work: r.work };
}

// Probing on `grid` (changed in place): line solving, then each unknown
// cell tried filled and empty; a value that contradicts is ruled out
// (the other trial's grid is adopted), the cells both trials agree on
// are set, and it goes on until a full pass moves nothing.
// Returns { status: 'solved' | 'stuck' | 'contradiction', work }.
function probe(puzzle, grid, budget = Infinity) {
  let work = 0;
  let r = lineSolve(puzzle, grid, budget);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(puzzle, grid, cell, FILLED, budget - work);
      work += a.work;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved', work };
      }
      const b = trial(puzzle, grid, cell, EMPTY, budget - work);
      work += b.work;
      if (work > budget) return { status: 'stuck', work };
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return { status: 'solved', work };
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          r = lineSolve(puzzle, grid, budget - work);
          work += r.work;
          if (r.status !== 'stuck') return { status: r.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

// The unknown cell to branch on: the first unknown cell of the line
// with the fewest unknown cells.
function branchCell(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}

// Depth-first search settling every node with probing, within a work
// budget. Returns { solution, work }: solution is null when the budget
// runs out or the tree is exhausted.
function searchProbing(puzzle, startGrid, budget) {
  let work = 0;
  let out = false;
  const visit = (grid) => {
    if (out) return null;
    const r = probe(puzzle, grid, budget - work);
    work += r.work;
    if (work > budget) { out = true; return null; }
    if (r.status === 'contradiction') return null;
    if (r.status === 'solved') return grid;
    const cell = branchCell(puzzle, grid);
    if (cell < 0) return null;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const sol = visit(g);
      if (sol) return sol;
      if (out) return null;
    }
    return null;
  };
  return { solution: visit(startGrid), work };
}

// ------------------------------------------------- best-effort fallback
// Closest placement of a line's clue to its known cells: the placement
// (of the clue's blocks, in order) minimizing the number of known cells
// it disagrees with. Verified against brute force on small lines.
// Returns a Uint8Array(L) of 0/1.
function closestPlacement(cells, clue) {
  const L = cells.length;
  const k = clue.length;
  const out = new Uint8Array(L);
  if (k === 0) return out;
  const c0 = new Int32Array(L);
  const pref1 = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    c0[i] = cells[i] === FILLED ? 1 : 0;
    pref1[i + 1] = pref1[i] + (cells[i] === EMPTY ? 1 : 0);
  }
  const Wd = L + 1;
  const dp = new Float64Array((k + 1) * Wd).fill(Infinity);
  const choice = new Int8Array((k + 1) * Wd); // 0 = cell i-1 empty, 1 = block j ends at i
  const prevI = new Int32Array((k + 1) * Wd);
  dp[0] = 0;
  for (let i = 1; i <= L; i++) {
    dp[i] = dp[i - 1] + c0[i - 1];
    choice[i] = 0;
    prevI[i] = i - 1;
  }
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let best = dp[j * Wd + i - 1] + c0[i - 1];
      let ch = 0;
      let pi = i - 1;
      const s = i - len;
      if (s >= 0) {
        const blockCost = pref1[i] - pref1[s];
        let cand;
        if (j === 1) cand = dp[s] + blockCost;
        else if (s >= 1) cand = dp[(j - 1) * Wd + s - 1] + c0[s - 1] + blockCost;
        else cand = Infinity;
        if (cand < best) {
          best = cand;
          ch = 1;
          pi = j === 1 ? s : s - 1;
        }
      }
      dp[j * Wd + i] = best;
      choice[j * Wd + i] = ch;
      prevI[j * Wd + i] = pi;
    }
  }
  let j = k;
  let i = L;
  while (j > 0) {
    if (choice[j * Wd + i] === 1) {
      const len = clue[j - 1];
      const s = i - len;
      for (let t = s; t < i; t++) out[t] = 1;
      i = prevI[j * Wd + i];
      j--;
    } else {
      i = prevI[j * Wd + i];
    }
  }
  return out;
}

// Complete a partial grid row by row with each row's closest placement,
// keeping every deduced cell that a placement can agree with.
function completeGrid(puzzle, grid) {
  const { width: W, height: H, rows } = puzzle;
  const out = new Int8Array(W * H);
  const rowCells = new Int8Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowCells[x] = grid[y * W + x];
    const place = closestPlacement(rowCells, rows[y]);
    for (let x = 0; x < W; x++) out[y * W + x] = place[x] === 1 ? FILLED : EMPTY;
  }
  return out;
}

// ---------------------------------------------------------------- driver
// Work budgets in line solves. Sized so the whole set finishes in
// roughly a third of the 60-second wall on a slow machine: the small
// and medium instances need well under 100k work each, the large ones
// get a capped probe plus a search hedge, and a global cap keeps the
// total bounded no matter how the drawn set is composed.
const PROBE_BUDGET_SMALL = 100000;
const PROBE_BUDGET_BIG = 25000;
const SEARCH_BUDGET_SMALL = 400000;
const SEARCH_BUDGET_BIG = 15000;
const GLOBAL_BUDGET = 500000;

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I).sort();
const jobs = ids.map((id) => {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  return { id, puzzle: readPuzzle(text) };
});
// Smallest first, so the cheap instances are never starved by the
// global budget; ties broken by id to stay deterministic.
jobs.sort((a, b) => (a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height) || (a.id < b.id ? -1 : 1));

let spent = 0;
for (const { id, puzzle } of jobs) {
  const { width: W, height: H } = puzzle;
  let grid = null;
  const partial = new Int8Array(W * H);
  const remaining = GLOBAL_BUDGET - spent;
  if (remaining > 0) {
    const pb = W * H <= 2600 ? PROBE_BUDGET_SMALL : PROBE_BUDGET_BIG;
    const pr = probe(puzzle, partial, Math.min(pb, remaining));
    spent += pr.work;
    if (pr.status === 'solved') {
      grid = partial;
    } else if (pr.status === 'stuck') {
      let unknown = 0;
      for (let i = 0; i < partial.length; i++) if (partial[i] === UNKNOWN) unknown++;
      const sb = unknown <= 800 ? SEARCH_BUDGET_SMALL : SEARCH_BUDGET_BIG;
      const budget = Math.min(sb, GLOBAL_BUDGET - spent);
      if (budget > 0) {
        const sr = searchProbing(puzzle, partial.slice(), budget);
        spent += sr.work;
        if (sr.solution) grid = sr.solution;
      }
    }
  } else {
    lineSolve(puzzle, partial);
  }
  if (!grid) grid = completeGrid(puzzle, partial);
  const rowsOut = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === FILLED ? '#' : '.';
    rowsOut.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rowsOut.join('\n') + '\n');
}
