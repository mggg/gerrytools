"""Local MILP assignment repair with iteratively generated connectivity cuts.

The supplied adjacency is authoritative; this module never derives it from
geometry. All solver optima are relative to the selected movable shell.
"""

from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from math import isfinite
from time import monotonic

import networkx as nx
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix


class RepairError(ValueError):
    """Invalid input or a solver failure."""


class RepairInfeasible(RepairError):
    """The configured local model has no feasible assignment."""


class RepairExhausted(RepairError):
    """A configured bound prevented a conclusion."""


@dataclass(frozen=True)
class RepairResult:
    """Validated assignment and the exact candidate region used to repair it."""

    assignment: dict[Hashable, Hashable]
    populations_before: dict[Hashable, int]
    populations_after: dict[Hashable, int]
    changed_nodes: frozenset[Hashable]
    population_moved: int
    movable_nodes: frozenset[Hashable]
    border_rings: int
    solver_calls: int
    connectivity_cuts: int
    elapsed_seconds: float
    fixed_nodes: frozenset[Hashable]


def _candidate_nodes(
    graph: nx.Graph,
    assignment: Mapping[Hashable, Hashable],
    populations: Mapping[Hashable, int],
    border_rings: int,
) -> set[Hashable]:
    rank = {node: i for i, node in enumerate(graph)}
    districts = tuple(dict.fromkeys(assignment.values()))
    shell = {
        node
        for node in graph
        if any(assignment[node] != assignment[neighbor] for neighbor in graph[node])
    }
    cores = {}
    for district in districts:
        components = list(
            nx.connected_components(
                graph.subgraph(node for node in graph if assignment[node] == district)
            )
        )
        core = max(
            components, key=lambda c: (sum(populations[n] for n in c), -min(rank[n] for n in c))
        )
        cores[district] = core
        for component in components:
            if component != core:
                shell.update(component)
    for _ in range(border_rings):
        # Materialize the next layer before updating: one ring means one hop.
        shell |= {neighbor for node in shell for neighbor in graph[node]}
    for core in cores.values():
        if not core - shell:
            shell.remove(max(core, key=lambda n: (populations[n], -rank[n])))
    return shell


def repair_assignment(
    graph: nx.Graph,
    assignment: Mapping[Hashable, Hashable],
    populations: Mapping[Hashable, int],
    *,
    pop_target: float,
    epsilon: float,
    border_rings: int = 1,
    max_shell_nodes: int = 2000,
    time_limit: float = 60,
    max_solver_calls: int = 100,
) -> RepairResult:
    """Minimize population reassigned, then nodes changed, within a local shell.

    Requires a connected undirected graph and an already population-balanced
    assignment. All shell nodes may take any existing district label; final
    connectivity is required using the supplied graph. Outside nodes stay fixed.
    One node in each largest original component stays fixed if the shell would
    otherwise consume that component. Equal-objective assignments need not be
    identical across solver versions. ``time_limit`` is a shared elapsed-time
    budget checked between solver calls; Python model construction can overrun it.

    Args:
        graph: Connected undirected simple graph with authoritative adjacency.
        assignment: Original district label for every graph node.
        populations: Nonnegative integer population for every graph node.
        pop_target: Positive population target for each district.
        epsilon: Maximum fractional deviation from the target, in [0, 1).
        border_rings: Additional simultaneous neighbor layers. Defaults to 1.
        max_shell_nodes: Maximum movable nodes. Defaults to 2000.
        time_limit: Shared time budget in seconds. Defaults to 60.
        max_solver_calls: Maximum MILP solves. Defaults to 100.

    Returns:
        A validated assignment and audit of changes and the configured model.

    Raises:
        RepairInfeasible: The configured shell and fixed labels admit no repair.
        RepairExhausted: A configured resource bound prevented a conclusion.
        RepairError: Input, solver output, or final validation is invalid.
    """
    started = monotonic()
    if graph.is_directed() or graph.is_multigraph() or not len(graph) or not nx.is_connected(graph):
        raise RepairError("graph must be a nonempty connected undirected simple graph")
    if set(assignment) != set(graph) or set(populations) != set(graph):
        raise RepairError("assignment and populations must cover graph nodes exactly")
    if not isfinite(pop_target) or pop_target <= 0 or not isfinite(epsilon) or not 0 <= epsilon < 1:
        raise RepairError("require finite pop_target > 0 and 0 <= epsilon < 1")
    for name, value, minimum in (
        ("border_rings", border_rings, 0),
        ("max_shell_nodes", max_shell_nodes, 1),
        ("max_solver_calls", max_solver_calls, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise RepairError(f"{name} must be an integer >= {minimum}")
    if not isfinite(time_limit) or time_limit <= 0:
        raise RepairError("time_limit must be finite and positive")
    pop = {}
    for node, value in populations.items():
        try:
            valid = (
                not isinstance(value, bool)
                and isfinite(value)
                and value >= 0
                and int(value) == value
            )
        except (TypeError, ValueError, OverflowError):
            valid = False
        if not valid:
            raise RepairError("populations must be nonnegative integers")
        pop[node] = int(value)
    original = dict(assignment)
    districts = tuple(dict.fromkeys(original[node] for node in graph))

    def totals(labels: Mapping[Hashable, Hashable]) -> dict[Hashable, int]:
        return {d: sum(pop[n] for n in graph if labels[n] == d) for d in districts}

    lower, upper = pop_target * (1 - epsilon), pop_target * (1 + epsilon)
    before = totals(original)
    if any(not lower <= p <= upper for p in before.values()):
        raise RepairError("input assignment must already satisfy population bounds")
    connected = all(
        nx.is_connected(graph.subgraph(n for n in graph if original[n] == d)) for d in districts
    )
    shell = set() if connected else _candidate_nodes(graph, original, pop, border_rings)
    if len(shell) > max_shell_nodes:
        raise RepairExhausted("movable shell exceeds max_shell_nodes")
    if sum(pop.values()) * (len(shell) + 1) + len(shell) >= 2**50:
        raise RepairError("population objective exceeds supported numerical range")
    keys = [(n, d) for n in graph if n in shell for d in districts]
    index = {key: i for i, key in enumerate(keys)}
    rows = []
    for node in graph:
        if node in shell:
            rows.append(({index[node, d]: 1 for d in districts}, 1, 1))
    for district in districts:
        fixed = sum(pop[n] for n in graph if n not in shell and original[n] == district)
        rows.append(({index[n, district]: pop[n] for n in shell}, lower - fixed, upper - fixed))
    objective = np.array(
        [pop[n] * (len(shell) + 1) + 1 if original[n] != d else 0 for n, d in keys], dtype=float
    )
    candidate = original
    calls = 0
    connectivity_cuts = 0
    while shell:
        remaining_time = time_limit - (monotonic() - started)
        if calls >= max_solver_calls or remaining_time <= 0:
            raise RepairExhausted("connectivity repair reached configured solver budget")
        matrix = lil_matrix((len(rows), len(keys)))
        for i, (coefficients, _, _) in enumerate(rows):
            for j, value in coefficients.items():
                matrix[i, j] = value
        result = milp(
            objective,
            integrality=np.ones(len(keys)),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(
                # SciPy accepts vector bounds; its inferred signature says float.
                matrix.tocsr(),
                np.asarray([r[1] for r in rows]),  # pyright: ignore[reportArgumentType]
                np.asarray([r[2] for r in rows]),  # pyright: ignore[reportArgumentType]
            ),
            options={"mip_rel_gap": 0.0, "time_limit": remaining_time},
        )
        calls += 1
        if result.status == 2:
            raise RepairInfeasible("no repair exists within the configured shell and anchors")
        if result.status == 1:
            raise RepairExhausted(result.message)
        if not result.success:
            raise RepairError(result.message)
        if result.x is None or len(result.x) != len(keys) or not np.all(np.isfinite(result.x)):
            raise RepairError("solver returned an invalid assignment vector")
        candidate = {n: original[n] for n in graph if n not in shell}
        for (node, district), value in zip(keys, result.x):
            if abs(value - round(value)) > 1e-5:
                raise RepairError("solver returned a nonintegral assignment vector")
            if value > 0.5:
                if node in candidate:
                    raise RepairError("solver assigned a node to multiple districts")
                candidate[node] = district
        if set(candidate) != set(graph):
            raise RepairError("solver left nodes unassigned")
        cuts = 0
        for district in districts:
            components = list(
                nx.connected_components(
                    graph.subgraph(n for n in graph if candidate[n] == district)
                )
            )
            if len(components) == 1:
                continue
            root = next(n for n in graph if n not in shell and original[n] == district)
            for component in components:
                if root in component:
                    continue
                boundary = {v for n in component for v in graph[n]} - component
                # Every retained member needs a same-district path crossing this
                # separator. A fixed member requires at least one boundary node.
                for node in component:
                    coefficients = {index[v, district]: 1 for v in boundary if v in shell}
                    fixed_neighbors = sum(
                        v not in shell and original[v] == district for v in boundary
                    )
                    if node in shell:
                        coefficients[index[node, district]] = -1
                        bound = -fixed_neighbors
                    else:
                        bound = 1 - fixed_neighbors
                    rows.append((coefficients, bound, np.inf))
                    cuts += 1
        if not cuts:
            break
        connectivity_cuts += cuts
    after = totals(candidate)
    if any(not lower <= p <= upper for p in after.values()):
        raise RepairError("solver assignment failed independent population validation")
    if not all(
        nx.is_connected(graph.subgraph(n for n in graph if candidate[n] == d)) for d in districts
    ):
        raise RepairError("solver assignment failed independent contiguity validation")
    changed = frozenset(n for n in graph if original[n] != candidate[n])
    return RepairResult(
        candidate,
        before,
        after,
        changed,
        sum(pop[n] for n in changed),
        frozenset(shell),
        border_rings,
        calls,
        connectivity_cuts,
        monotonic() - started,
        frozenset(set(graph) - shell),
    )
