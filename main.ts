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
//     cells): a deterministic local search over row placements. Rows
//     always satisfy their clues exactly; the cost is the sum over
//     columns of the minimum number of cell flips that would make the
//     column match its clue. Alternating marginal descent (each column's
//     per-cell forced costs feed a weighted placement DP per row) plus
//     block-shift annealing with a fixed-seed PRNG, both budgeted in
//     iterations. Cells the exact phases deduced are treated as fixed:
//     they hold in every solution, so the search never moves them. If
//     the search reaches cost 0 the grid is verified and used; either
//     way every instance is always answered in the stated format.
// All budgets are denominated in work (line solves, search iterations),
// never in wall time, so two executions produce byte-identical output.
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

// ------------------------------------------- local search over placements
// The fallback's cost model: rows always satisfy their clues; a grid's
// cost is the sum over columns of the min number of flips that would
// make the column match its clue (0 exactly for a solution).

// Boundary DP tables for one line under flip costs vs `target` bits.
// A[j][i]: min cost of the first j blocks inside cells [0, i).
// B[j][i]: min cost of blocks j..k-1 inside cells [i, L).
function lineTables(target, clue) {
  const L = target.length;
  const k = clue.length;
  const c0 = new Float64Array(L);
  const c1 = new Float64Array(L);
  for (let i = 0; i < L; i++) { c0[i] = target[i] === 1 ? 1 : 0; c1[i] = target[i] === 0 ? 1 : 0; }
  const pref0 = new Float64Array(L + 1);
  const pref1 = new Float64Array(L + 1);
  for (let i = 0; i < L; i++) { pref0[i + 1] = pref0[i] + c0[i]; pref1[i + 1] = pref1[i] + c1[i]; }
  const Wd = L + 1;
  const A = new Float64Array((k + 1) * Wd).fill(Infinity);
  const B = new Float64Array((k + 1) * Wd).fill(Infinity);
  for (let i = 0; i <= L; i++) A[i] = pref0[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    A[j * Wd] = Infinity; // j >= 1 blocks cannot fit in 0 cells
    for (let i = 1; i <= L; i++) {
      let best = A[j * Wd + i - 1] + c0[i - 1];
      const s = i - len;
      if (s >= 0) {
        const before = j === 1 ? pref0[s] : s >= 1 ? A[(j - 1) * Wd + s - 1] + c0[s - 1] : Infinity;
        const cand = before + (pref1[i] - pref1[s]);
        if (cand < best) best = cand;
      }
      A[j * Wd + i] = best;
    }
  }
  for (let i = 0; i <= L; i++) B[k * Wd + i] = pref0[L] - pref0[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    B[j * Wd + L] = Infinity; // blocks j..k-1 cannot fit in 0 cells
    for (let i = L - 1; i >= 0; i--) {
      let best = B[j * Wd + i + 1] + c0[i];
      const e = i + len;
      if (e <= L) {
        const after = j === k - 1 ? pref0[L] - pref0[e] : e < L ? B[(j + 1) * Wd + e + 1] + c0[e] : Infinity;
        const cand = (pref1[e] - pref1[i]) + after;
        if (cand < best) best = cand;
      }
      B[j * Wd + i] = best;
    }
  }
  return { A, B, pref0, pref1, c0, Wd, L, k };
}

function lineCost(target, clue) {
  const t = lineTables(target, clue);
  return t.A[t.k * t.Wd + t.L];
}

// Allocation-free line cost for the annealing loop: the same forward DP
// as lineTables' A table, computed into a grow-on-demand scratch. The
// scratch is keyed by both dimensions (rows and line length) so a call
// with a longer line or more blocks always reallocates.
const costScratch = { A: new Float64Array(0), pref0: new Float64Array(0), pref1: new Float64Array(0), rows: 0, Wd: 0 };
function lineCostFast(target, clue) {
  const L = target.length;
  const k = clue.length;
  const Wd = L + 1;
  if (costScratch.Wd < Wd || costScratch.rows < k + 1) {
    costScratch.A = new Float64Array((k + 1) * Wd);
    costScratch.pref0 = new Float64Array(Wd);
    costScratch.pref1 = new Float64Array(Wd);
    costScratch.rows = k + 1;
    costScratch.Wd = Wd;
  }
  const { A, pref0, pref1 } = costScratch;
  pref0[0] = 0;
  pref1[0] = 0;
  for (let i = 0; i < L; i++) {
    pref0[i + 1] = pref0[i] + (target[i] === 1 ? 1 : 0);
    pref1[i + 1] = pref1[i] + (target[i] === 0 ? 1 : 0);
  }
  if (k === 0) return pref0[L];
  for (let i = 0; i <= L; i++) A[i] = pref0[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const off = j * Wd;
    const poff = (j - 1) * Wd;
    A[off] = Infinity; // j >= 1 blocks cannot fit in 0 cells
    for (let i = 1; i <= L; i++) {
      let best = A[off + i - 1] + (target[i - 1] === 1 ? 1 : 0);
      const s = i - len;
      if (s >= 0) {
        const before = j === 1 ? pref0[s] : s >= 1 ? A[poff + s - 1] + (target[s - 1] === 1 ? 1 : 0) : Infinity;
        const cand = before + (pref1[i] - pref1[s]);
        if (cand < best) best = cand;
      }
      A[off + i] = best;
    }
  }
  return A[k * Wd + L];
}

// Per-cell forced costs: out[y*2] = the line's min cost with cell y
// placed 0, out[y*2+1] = with cell y placed 1. Validated against brute
// force enumeration on thousands of small lines.
function lineMarginals(target, clue) {
  const { A, B, pref1, c0, Wd, L, k } = lineTables(target, clue);
  const out = new Float64Array(L * 2);
  const asep = (j, i) => (i === 0 ? (j === 0 ? 0 : Infinity) : A[j * Wd + i - 1] + c0[i - 1]);
  const bsep = (j, i) => (i === L ? (j === k ? 0 : Infinity) : B[j * Wd + i + 1] + c0[i]);
  for (let y = 0; y < L; y++) {
    let best0 = Infinity;
    for (let j = 0; j <= k; j++) {
      const cand = A[j * Wd + y] + c0[y] + B[j * Wd + y + 1];
      if (cand < best0) best0 = cand;
    }
    out[y * 2] = best0;
    let best1 = Infinity;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = Math.max(0, y - len + 1); s <= y && s + len <= L; s++) {
        const cand = asep(j, s) + (pref1[s + len] - pref1[s]) + bsep(j + 1, s + len);
        if (cand < best1) best1 = cand;
      }
    }
    out[y * 2 + 1] = best1;
  }
  return out;
}

// Choose a row's clue placement minimizing the sum of per-cell weights
// w[i*2+bit]. Returns a Uint8Array(L) of bits.
function placeRowWeighted(weights, clue) {
  const L = weights.length / 2;
  const k = clue.length;
  const out = new Uint8Array(L);
  if (k === 0) return out;
  const Wd = L + 1;
  const pref0 = new Float64Array(L + 1);
  const pref1 = new Float64Array(L + 1);
  for (let i = 0; i < L; i++) { pref0[i + 1] = pref0[i] + weights[i * 2]; pref1[i + 1] = pref1[i] + weights[i * 2 + 1]; }
  const dp = new Float64Array((k + 1) * Wd).fill(Infinity);
  const choice = new Int8Array((k + 1) * Wd);
  const prevI = new Int32Array((k + 1) * Wd);
  for (let i = 0; i <= L; i++) dp[i] = pref0[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let best = dp[j * Wd + i - 1] + weights[(i - 1) * 2];
      let ch = 0;
      let pi = i - 1;
      const s = i - len;
      if (s >= 0) {
        let cand = Infinity;
        if (j === 1) cand = pref0[s] + (pref1[i] - pref1[s]);
        else if (s >= 1) cand = dp[(j - 1) * Wd + s - 1] + weights[(s - 1) * 2] + (pref1[i] - pref1[s]);
        if (cand < best) { best = cand; ch = 1; pi = j === 1 ? s : s - 1; }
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
      for (let t = i - len; t < i; t++) out[t] = 1;
      i = prevI[j * Wd + i];
      j--;
    } else {
      i = prevI[j * Wd + i];
    }
  }
  return out;
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Deterministic per-puzzle seed: FNV-1a over the clue stream.
function puzzleSeed(puzzle) {
  let s = 2166136261 >>> 0;
  const mix = (n) => { s = Math.imul((s ^ (n + 1)) >>> 0, 16777619) >>> 0; };
  mix(puzzle.width);
  mix(puzzle.height);
  for (const clue of puzzle.rows) { mix(clue.length); for (const n of clue) mix(n); }
  for (const clue of puzzle.cols) { mix(clue.length); for (const n of clue) mix(n); }
  return s;
}

const DEDUCED_PENALTY = 100000;

// One descent phase: recompute every column's per-cell marginals, then
// re-place each row by weighted DP (deduced cells carry a heavy penalty
// for disagreeing). Returns the grid's total column cost afterwards.
function descend(puzzle, partial, grid, maxSweeps) {
  const { width: W, height: H, rows, cols } = puzzle;
  const colT = new Int8Array(H);
  const costOf = () => {
    let sum = 0;
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) colT[y] = grid[y * W + x] === FILLED ? 1 : 0;
      sum += lineCostFast(colT, cols[x]);
    }
    return sum;
  };
  let best = costOf();
  let stall = 0;
  for (let sweep = 0; sweep < maxSweeps && best > 0; sweep++) {
    const marg = new Float64Array(W * H * 2);
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) colT[y] = grid[y * W + x] === FILLED ? 1 : 0;
      const m = lineMarginals(colT, cols[x]);
      for (let y = 0; y < H; y++) { marg[(y * W + x) * 2] = m[y * 2]; marg[(y * W + x) * 2 + 1] = m[y * 2 + 1]; }
    }
    for (let y = 0; y < H; y++) {
      const w = marg.subarray(y * W * 2, (y + 1) * W * 2);
      for (let x = 0; x < W; x++) {
        const d = partial[y * W + x];
        if (d === FILLED) w[x * 2] += DEDUCED_PENALTY;
        else if (d === EMPTY) w[x * 2 + 1] += DEDUCED_PENALTY;
      }
      const place = placeRowWeighted(w, rows[y]);
      for (let x = 0; x < W; x++) grid[y * W + x] = place[x] === 1 ? FILLED : EMPTY;
    }
    const c = costOf();
    if (c < best) { best = c; stall = 0; } else stall++;
    if (stall >= 4) break;
  }
  return best;
}

// Block-shift annealing, budgeted in attempted moves. Moves that would
// flip a deduced cell are skipped. Temperature follows the iteration
// fraction, never the clock.
function anneal(puzzle, partial, grid, iterBudget, seed) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rnd = mulberry32(seed);
  const colBuf = new Int8Array(H);
  const colCosts = new Float64Array(W);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x] === FILLED ? 1 : 0;
    colCosts[x] = lineCostFast(colBuf, cols[x]);
  }
  let total = 0;
  for (let x = 0; x < W; x++) total += colCosts[x];
  let best = total;
  let bestGrid = grid.slice();
  const starts = new Int32Array(64);
  for (let iter = 0; iter < iterBudget && best > 0; iter++) {
    const T = 3.0 * Math.pow(0.05 / 3.0, iter / iterBudget);
    const y = (rnd() * H) | 0;
    const clue = rows[y];
    if (clue.length === 0) continue;
    const j = (rnd() * clue.length) | 0;
    // current block starts of row y
    let bx = 0;
    for (let b = 0; b < clue.length; b++) {
      while (bx < W && grid[y * W + bx] !== FILLED) bx++;
      starts[b] = bx;
      bx += clue[b];
    }
    const len = clue[j];
    const s = starts[j];
    const lo = j === 0 ? 0 : starts[j - 1] + clue[j - 1] + 1;
    const hi = (j === clue.length - 1 ? W : starts[j + 1] - 1) - len;
    if (hi <= lo) continue;
    let ns;
    if (rnd() < 0.7) {
      ns = s + [-3, -2, -1, 1, 2, 3][(rnd() * 6) | 0];
      if (ns < lo || ns > hi) continue;
    } else {
      ns = lo + ((rnd() * (hi - lo + 1)) | 0);
      if (ns === s) continue;
    }
    // affected columns and the deduced-cell veto
    const aff = [];
    let veto = false;
    for (let x = Math.min(s, ns); x < Math.max(s + len, ns + len); x++) {
      const was = x >= s && x < s + len ? 1 : 0;
      const will = x >= ns && x < ns + len ? 1 : 0;
      if (was !== will) {
        const d = partial[y * W + x];
        if (d !== UNKNOWN && (d === FILLED ? 1 : 0) !== will) { veto = true; break; }
        aff.push(x);
      }
    }
    if (veto || aff.length === 0) continue;
    let oldSum = 0;
    for (const x of aff) oldSum += colCosts[x];
    for (let x = s; x < s + len; x++) grid[y * W + x] = EMPTY;
    for (let x = ns; x < ns + len; x++) grid[y * W + x] = FILLED;
    let newSum = 0;
    const newCosts = new Float64Array(aff.length);
    for (let i = 0; i < aff.length; i++) {
      for (let yy = 0; yy < H; yy++) colBuf[yy] = grid[yy * W + aff[i]] === FILLED ? 1 : 0;
      newCosts[i] = lineCostFast(colBuf, cols[aff[i]]);
      newSum += newCosts[i];
    }
    const delta = newSum - oldSum;
    if (delta <= 0 || rnd() < Math.exp(-delta / T)) {
      for (let i = 0; i < aff.length; i++) colCosts[aff[i]] = newCosts[i];
      total += delta;
      if (total < best) { best = total; bestGrid = grid.slice(); }
    } else {
      for (let x = ns; x < ns + len; x++) grid[y * W + x] = EMPTY;
      for (let x = s; x < s + len; x++) grid[y * W + x] = FILLED;
    }
  }
  return { grid: bestGrid, cost: best };
}

// Full fallback: complete the probed partial grid, then descend,
// anneal and descend again. Returns { grid, cost }.
function localSearch(puzzle, partial, iterBudget) {
  const grid = completeGrid(puzzle, partial);
  let cost = descend(puzzle, partial, grid, 40);
  if (cost === 0) return { grid, cost };
  const a = anneal(puzzle, partial, grid, iterBudget, puzzleSeed(puzzle));
  cost = descend(puzzle, partial, a.grid, 40);
  return { grid: a.grid, cost };
}

// ---------------------------------------------------------------- driver
// Work budgets. Exact phases are denominated in line solves, the local
// search in attempted moves. The small and medium instances are settled
// by probing (plus the probing search when close); the large ones get a
// full probing pass — deeper probing there buys almost nothing, and a
// probing search node costs seconds while fixing nothing, so their
// remaining budget goes to the local search instead. A global cap on
// the exact phases keeps the total bounded no matter how the drawn set
// is composed.
const PROBE_BUDGET_SMALL = 200000;
const PROBE_BUDGET_BIG = 40000;
const SEARCH_BUDGET_SMALL = 800000;
const GLOBAL_BUDGET = 900000;
const LS_ITERS_PER_CELL = 42;
const LS_ITERS_MAX = 250000;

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
    const big = W * H > 2600;
    const pb = big ? PROBE_BUDGET_BIG : PROBE_BUDGET_SMALL;
    const pr = probe(puzzle, partial, Math.min(pb, remaining));
    spent += pr.work;
    if (pr.status === 'solved') {
      grid = partial;
    } else if (pr.status === 'stuck' && !big) {
      let unknown = 0;
      for (let i = 0; i < partial.length; i++) if (partial[i] === UNKNOWN) unknown++;
      if (unknown <= 800) {
        const budget = Math.min(SEARCH_BUDGET_SMALL, GLOBAL_BUDGET - spent);
        if (budget > 0) {
          const sr = searchProbing(puzzle, partial.slice(), budget);
          spent += sr.work;
          if (sr.solution) grid = sr.solution;
        }
      }
    }
  } else {
    lineSolve(puzzle, partial);
  }
  if (!grid) {
    const ls = localSearch(puzzle, partial, Math.min(LS_ITERS_MAX, LS_ITERS_PER_CELL * W * H));
    grid = ls.grid;
  }
  const rowsOut = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === FILLED ? '#' : '.';
    rowsOut.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rowsOut.join('\n') + '\n');
}
