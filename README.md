[![a](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
![b](https://make.fun/badge/nonogram-solver-01-run-20261202/surebe/nonogram-solver/rank.svg)
![c](https://make.fun/badge/nonogram-solver-01-run-20261202/surebe/nonogram-solver/reward.svg)

# Nonogram solver

One Node 22 program (`main.ts`) that answers all 10 nonograms of a set in
one run. Exact line solving (forward/backward DP per line) to a fixed point,
then depth-first search, solves the small instances outright; a deterministic
simulated-annealing fallback (rows always satisfy their row clues, cost is
the sum over columns of the minimum flips to match the column clue) takes
on the large random instances. Work is budgeted by iteration and line-solve
counts, never by the clock, so two runs write byte-identical answers.

Practice set (kit): **400,000** — i001–i004 solved (1,000,000 each),
i005–i010 answered in format but unsolved. House baseline line-guess 1.0.0
scores 200,000 on the same set.

[Bounty: nonogram-solver-01-run-20261202](https://make.fun/bounty/nonogram-solver-01-run-20261202)
