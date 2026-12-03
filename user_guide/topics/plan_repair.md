# Experimental initial-assignment repair

This experimental utility prepares disconnected initial district assignments
before MCMC. It is proposed for feedback on package placement, candidate
selection, and optimization design; it is not presented as merge-ready.

The input is a connected, undirected NetworkX graph, a node-to-district mapping,
and a population mapping. Geometry is unnecessary: road contiguity, ferry links,
and other adjacency decisions are already expressed in the supplied graph.

```python
from gerrytools.plan_repair import repair_assignment

result = repair_assignment(
    graph,
    assignment,
    populations,
    pop_target=sum(populations.values()) / len(set(assignment.values())),
    epsilon=0.02,
)
repaired_assignment = result.assignment
```

For a GerryChain graph, explicitly convert to NetworkX using the public
conversion API for the installed GerryChain version. Keep assignment and
population mapping keys aligned with the converted node IDs. The returned
assignment can then be used to construct a GerryChain partition.

## Candidate region

The initial movable region contains both endpoints of every edge crossing an
original district boundary and all nodes outside each district's largest
population component. One additional layer of graph neighbors is included by
default (`border_rings=1`). Each layer is computed simultaneously, so one ring
means one graph hop. Nodes outside that region remain fixed. If a retained
component would have no fixed nodes, its highest-population node is fixed, with
graph order breaking ties.

All existing district labels are permitted for each movable node. Connectivity
constraints determine which assignments are possible. This differs from the
earlier GerryChain prototype's restriction to original neighboring labels and
affected districts. These are distinct candidate models; their shell counts,
runtime, and optimal solutions must be evaluated separately.

## Connectivity and optimization

The MILP enforces exactly one label per movable node and population bounds for
every district. It minimizes integer population reassigned, then the number of
nodes changed. A multiplier larger than the movable node count gives population
priority; oversized objectives are rejected to bound floating-point coefficients.

After each optimal solve, district components are checked independently. For
each component disconnected from its fixed root, separator constraints require
any retained member to connect through a same-district boundary node. Fixed
members impose an unconditional connection requirement. These constraints are
necessary for any connected solution and exclude the disconnected incumbent.
The loop stops at a connected optimum or an explicit failure/limit.

Thus a returned solution is solver-optimal for the chosen fixed nodes, shell,
population bounds, and labels, subject to HiGHS numerical tolerances. It is not
a certificate of unrestricted statewide optimality or a balancing utility for
an initially out-of-range plan. Equal optima can yield different assignments
across solver versions.

The result records changed nodes, reassigned population, before/after district
populations, complete movable and fixed node sets, ring count, solver calls,
connectivity cut count, and elapsed time.

## Limits and validation

Defaults are 2,000 movable nodes, 60 seconds, and 100 solver calls. The time
budget is shared across calls, checked between calls, and passed to HiGHS as
remaining time. Python model construction can exceed the elapsed budget.
`RepairInfeasible` means the selected model is infeasible; `RepairExhausted`
means a configured limit prevented a conclusion; `RepairError` covers invalid
input or other solver/validation failures. No partial incumbent is returned.

Focused tests include an exact compensating exchange, unchanged valid plans,
invalid populations, solver termination handling, shell limits, and exhaustive
enumeration of small connected graphs using the same fixed nodes. Both unequal
and equal populations are tested against the population-first, node-count-second
objective. The tests also check that one ring is a simultaneous one-hop layer.

The reproduction script `scripts/diagnose_plan_repair.py` accepts a local
GerryChain adjacency JSON and prints input/code hashes, configuration, runtime,
software versions, and all changed labels. It uses NetworkX to load the input;
GerryChain is unnecessary for the solve. Historical state data and roadgraph
validation notes remain outside this contribution. Broader-state validation and
the full GerryTools development checks remain outstanding.

## Evaluation and future scope

See [the stress-test report](plan_repair_stress.md) for exhaustive small-case
comparisons, larger-grid results, and observed runtime limits.

Whole VTDs are indivisible in this model. A tighter target can make the local
problem infeasible; one-person precision may require smaller input units. The
prototype continues to require an initially population-balanced plan, rather
than silently introducing a general balancing phase. Future work on balancing
should be discussed with maintainers as a separate scope decision.
