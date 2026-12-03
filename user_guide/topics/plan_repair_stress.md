# Plan-repair stress testing — 1 December 2026

These results evaluate the local GerryTools prototype, not the implementation in
the GerryChain draft. No production algorithm changes were necessary in this
pass. Python 3.14.7, SciPy 1.18.0, NetworkX 3.6.1, macOS development environment.
Solver source SHA256:
`90c44189ed63f786a0aac1003b9baa41d4b96ebdfc8d48c3d966d21b7eee00a5`.

## Independent exhaustive oracle

Command (from the worktree root):

```console
PYTHONPATH=. python scripts/stress_plan_repair.py --cases 3000 --seed 20261201
```

Of 3,000 generated cases, 2,996 met the configured input-balance range. These
used five to eight nodes, two to four districts, unequal integer populations
including zeros, and zero, one, or two border rings. The graph generator adds
random edges to a spanning path. This family does not cover every graph shape.

For each case an independent oracle enumerated all assignments of the selected
shell, using tabulated connected/population-valid subsets. The shell came from
the production selector, so this verifies optimization conditional on that
selection, not the correctness or suitability of every shell policy. Separate
tests check the one-hop ring definition and fixed-node preservation.

- 2,278 feasible results matched both objective levels: minimum population
  reassigned, then minimum changed-node count.
- 718 infeasible models matched oracle infeasibility.
- 1,524 feasible cases required multiple solver calls.
- 669 feasible cases included zero-population nodes.
- No invalid result, objective mismatch, or false infeasibility was found.

The exhaustive portion took approximately 28.5 seconds. Four generated inputs
were skipped because their source imbalance exceeded the harness's range.

## Scaling and disruption

Grid assignments start as equal-population stripes, with label swaps introducing
disconnections. Every case retains a known feasible witness: the original
stripes agree with all fixed labels. Results below use unit node populations,
one ring, exact population balance, at most 100 solver calls, and a five-second
time budget. Larger-case optima rely on the solver status, not exhaustive proof.

| Nodes | Districts | Swap attempts | Movable nodes | Outcome | Seconds |
|---:|---:|---:|---:|---|---:|
| 144 | 3 | 1 | 109 | Optimum, 2 changes | 0.03 |
| 400 | 4 | 1 | 260 | Optimum, 2 changes | 0.12 |
| 1,024 | 4 | 1 | 406 | Optimum, 2 changes | 0.13 |
| 1,024 | 8 | 1 | 904 | Optimum, 2 changes | 0.92 |
| 400 | 4 | 12 | 300 | Optimum, 13 changes | 0.27 |
| 400 | 4 | 50 | 379 | Time exhausted | 5.03 |
| 784 | 28 | 1 | 756 | Optimum, 2 changes | 0.81 |

The 50-swap case also exhausted a 30-second budget after approximately 30.03
seconds. Reproduce that budget using `--grid-time-limit 30` (this reruns all
grid cases). The default 60-second budget was not evaluated for that case.
Exhaustion returned no candidate assignment and was not reported as infeasibility.
The raw five-second results are in
`scripts/stress_results_2026-12-01.json`.

The hard case is known feasible. It demonstrates that damage to the supplied
plan can dominate runtime even on a 400-node graph. Simpler large-grid success
must not be interpreted as broad scalability. This is a useful question for
maintainer discussion: compare separator-cut performance with a flow model,
warm starts, or stronger cuts before selecting a final formulation.

## Edge conditions and state rerun

Focused regression tests exercise zero-population fragments, mixed hashable
labels, input preservation, invalid graphs, real cut-round/time exhaustion,
solver status distinctions, articulation-point infeasibility, and rejection of
oversized objectives. A compensating exchange also retained the expected optimum
with populations scaled by 1, 10^6, 10^9, and 10^11. This is limited numerical
testing, not a proof of numerical reliability throughout the accepted range.

The historical New Mexico input was rerun separately using
`scripts/diagnose_plan_repair.py`: one ring, epsilon 0.02, default limits. It
again returned 392 movable nodes, two changes, 2,343 people reassigned, 16 solver
calls and 385 cuts in approximately 0.63 seconds. Exact input vintage, build and
code provenance, moves, and populations remain recorded in the roadgraph QA
notes. This is the same older 2020 input; no near-final roadgraphs were tested.

The focused suite now passes 29 tests. Only the focused module tests, lint, and targeted type checks were run in this
pass. Full GerryTools integration, supported-version CI, and representative
multi-state roadgraph benchmarks remain outstanding.
