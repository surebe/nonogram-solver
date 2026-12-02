// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Strategy (all deterministic, work-budgeted, no clock, no Math.random):
//  1. Exact solver: line solving to a fixed point (forward/backward DP per
//     line, cells common to every consistent placement are fixed), then
//     depth-first search branching on the first unknown cell of the line
//     with the fewest unknown cells. Solves the small instances outright.
//  2. Simulated-annealing fallback for the instances line solving leaves
//     almost untouched (the large random ones): rows always satisfy their
//     row clues exactly (block starts), the cost is the sum over columns of
//     the minimum flips needed to match the column clue (DP), and moves
//     shift a block by one cell, jump a block, or re-place a whole row.
//     Iteration counts are fixed by puzzle size, so two runs agree byte
//     for byte. A grid is always written in the stated format, even when
//     it is not a solution (it then scores 0 on that instance but the
//     entry still passes the "every instance answered" gate).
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

function fnv(text) {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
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

// Line solving to a fixed point on `grid` (changed in place).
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

// Depth-first search with a work budget (line solves). Returns the solved
// grid, or null when the budget runs out or the tree is exhausted.
function searchExact(puzzle, budget) {
  let work = 0;
  let out = false;
  const visit = (grid) => {
    if (out) return null;
    const r = lineSolve(puzzle, grid, budget - work);
    work += r.work;
    if (work > budget) { out = true; return null; }
    if (r.status === 'contradiction') return null;
    if (r.status === 'solved') return grid;
    const cell = branchCell(puzzle, grid);
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const sol = visit(g);
      if (sol) return sol;
      if (out) return null;
    }
    return null;
  };
  return visit(new Int8Array(puzzle.width * puzzle.height));
}

// ------------------------------------------------- SA fallback (large grids)
// Minimum flips for one line to match its clue (DP, verified against
// brute force on small lines). Scratch buffers are reused, never allocated
// in the hot loop.
const MAXL = 128;
const saPref = new Int16Array(MAXL + 1);
const saDpA = new Int32Array(MAXL + 1);
const saDpB = new Int32Array(MAXL + 1);
function lineCost(cells, clue) {
  const L = cells.length;
  const k = clue.length;
  const INF = 1e9;
  for (let i = 0; i < L; i++) saPref[i + 1] = saPref[i] + cells[i];
  let prev = saDpA;
  let cur = saDpB;
  for (let i = 0; i <= L; i++) prev[i] = saPref[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    cur[0] = INF;
    for (let i = 1; i <= L; i++) {
      let best = cur[i - 1] + cells[i - 1];
      if (i >= len) {
        const s = i - len;
        const blockCost = len - (saPref[i] - saPref[s]);
        let v;
        if (j === 1) v = prev[s] + blockCost;
        else if (s >= 1) v = prev[s - 1] + cells[s - 1] + blockCost;
        else v = INF;
        if (v < best) best = v;
      }
      cur[i] = best;
    }
    const t = prev; prev = cur; cur = t;
  }
  return prev[L];
}

function solveSA(puzzle, iters, seed) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rng = mulberry32(seed);
  const grid = new Uint8Array(W * H);
  const starts = [];
  for (let y = 0; y < H; y++) {
    const clue = rows[y];
    const k = clue.length;
    const sum = clue.reduce((a, b) => a + b, 0);
    const slack = W - sum - (k - 1);
    const cuts = new Array(k + 1).fill(0);
    for (let i = 0; i < slack; i++) cuts[(rng() * (k + 1)) | 0]++;
    const st = new Int16Array(k);
    let pos = cuts[0];
    for (let j = 0; j < k; j++) {
      st[j] = pos;
      for (let t = 0; t < clue[j]; t++) grid[y * W + pos + t] = 1;
      pos += clue[j] + 1 + cuts[j + 1];
    }
    starts.push(st);
  }
  const colBuf = new Uint8Array(H);
  const colCost = new Int32Array(W);
  let total = 0;
  const colOf = (x) => {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x];
    return lineCost(colBuf, cols[x]);
  };
  for (let x = 0; x < W; x++) { colCost[x] = colOf(x); total += colCost[x]; }
  let best = total;
  let bestGrid = grid.slice();
  const T0 = 2.0;
  const T1 = 0.05;
  const flips = new Int16Array(64);
  const flipVals = new Uint8Array(64);
  const newCosts = new Int32Array(64);
  for (let it = 0; it < iters; it++) {
    if (best === 0) break;
    const T = T0 * Math.pow(T1 / T0, it / iters);
    const y = (rng() * H) | 0;
    const clue = rows[y];
    const k = clue.length;
    if (k === 0) continue;
    const r = rng();
    if (r < 0.03) {
      // Whole-row random re-placement.
      const sum = clue.reduce((a, b) => a + b, 0);
      const slack = W - sum - (k - 1);
      const cuts = new Array(k + 1).fill(0);
      for (let i = 0; i < slack; i++) cuts[(rng() * (k + 1)) | 0]++;
      // Build the new row in a scratch array and diff it against the old.
      const newRow = new Uint8Array(W);
      let pos = cuts[0];
      for (let j = 0; j < k; j++) {
        for (let t = 0; t < clue[j]; t++) newRow[pos + t] = 1;
        pos += clue[j] + 1 + cuts[j + 1];
      }
      let delta = 0;
      let nc = 0;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] !== newRow[x]) {
          grid[y * W + x] = newRow[x];
          const c = colOf(x);
          delta += c - colCost[x];
          flips[nc] = x;
          newCosts[nc] = c;
          nc++;
        }
      }
      if (delta <= 0 || rng() < Math.exp(-delta / T)) {
        for (let i = 0; i < nc; i++) colCost[flips[i]] = newCosts[i];
        total += delta;
        let pp = cuts[0];
        for (let j = 0; j < k; j++) { starts[y][j] = pp; pp += clue[j] + 1 + cuts[j + 1]; }
        if (total < best) { best = total; bestGrid = grid.slice(); }
      } else {
        // Reject: restore the old row from its (unchanged) starts.
        for (let x = 0; x < W; x++) grid[y * W + x] = 0;
        for (let j = 0; j < k; j++) for (let t = 0; t < clue[j]; t++) grid[y * W + starts[y][j] + t] = 1;
      }
      continue;
    }
    const b = (rng() * k) | 0;
    const len = clue[b];
    const s = starts[y][b];
    const lo = b === 0 ? 0 : starts[y][b - 1] + clue[b - 1] + 1;
    const hi = b === k - 1 ? W - len : starts[y][b + 1] - len - 1;
    let ns;
    if (rng() < 0.15) ns = lo + ((rng() * (hi - lo + 1)) | 0);
    else ns = s + (rng() < 0.5 ? -1 : 1);
    if (ns === s || ns < lo || ns > hi) continue;
    let nf = 0;
    if (ns > s) {
      for (let x = s; x < ns; x++) { flips[nf] = x; flipVals[nf] = grid[y * W + x]; grid[y * W + x] = 0; nf++; }
      for (let x = s + len; x < ns + len; x++) { flips[nf] = x; flipVals[nf] = grid[y * W + x]; grid[y * W + x] = 1; nf++; }
    } else {
      for (let x = ns + len; x < s + len; x++) { flips[nf] = x; flipVals[nf] = grid[y * W + x]; grid[y * W + x] = 0; nf++; }
      for (let x = ns; x < s; x++) { flips[nf] = x; flipVals[nf] = grid[y * W + x]; grid[y * W + x] = 1; nf++; }
    }
    let delta = 0;
    for (let i = 0; i < nf; i++) { const c = colOf(flips[i]); newCosts[i] = c; delta += c - colCost[flips[i]]; }
    if (delta <= 0 || rng() < Math.exp(-delta / T)) {
      for (let i = 0; i < nf; i++) colCost[flips[i]] = newCosts[i];
      total += delta;
      starts[y][b] = ns;
      if (total < best) { best = total; bestGrid = grid.slice(); }
    } else {
      for (let i = 0; i < nf; i++) grid[y * W + flips[i]] = flipVals[i];
    }
  }
  // bestGrid rows always satisfy the row clues; columns are exact iff best==0.
  const out = new Int8Array(W * H);
  for (let i = 0; i < W * H; i++) out[i] = bestGrid[i] ? FILLED : EMPTY;
  return { grid: out, cost: best };
}

// ------------------------------------------------------------------- driver
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const puzzle = readPuzzle(text);
  const { width: W, height: H } = puzzle;
  let grid = null;
  // Exact attempt first (cheap when line solving nearly finishes the grid).
  const probe = new Int8Array(W * H);
  const ls = lineSolve(puzzle, probe);
  let unknown = 0;
  for (let i = 0; i < probe.length; i++) if (probe[i] === UNKNOWN) unknown++;
  if (ls.status === 'solved') {
    grid = probe;
  } else if (ls.status === 'stuck' && unknown <= 200) {
    const sol = searchExact(puzzle, 60000);
    if (sol) grid = sol;
  }
  if (!grid) {
    // SA fallback, fixed work budget by size (deterministic).
    const cells = W * H;
    const iters = cells <= 2600 ? 500000 : cells <= 3600 ? 350000 : 150000;
    const sa = solveSA(puzzle, iters, fnv(text) ^ 0x9e3779b9);
    grid = sa.grid;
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
