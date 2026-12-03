import itertools
import random
from types import SimpleNamespace
from unittest.mock import patch

import networkx as nx
import pytest

from gerrytools.plan_repair import RepairError, RepairExhausted, RepairInfeasible, repair_assignment
from gerrytools.plan_repair.milp import _candidate_nodes


def test_border_exchange():
    graph = nx.path_graph(5)
    original = {0: "A", 1: "A", 2: "B", 3: "B", 4: "A"}
    pop = {0: 10, 1: 10, 2: 10, 3: 20, 4: 10}
    result = repair_assignment(graph, original, pop, pop_target=30, epsilon=0)
    assert result.assignment == {0: "A", 1: "A", 2: "A", 3: "B", 4: "B"}
    assert result.population_moved == 20
    assert result.changed_nodes == {2, 4}
    assert result.connectivity_cuts > 0
    assert result.solver_calls > 1
    assert original[4] == "A"


def test_connected_assignment_is_unchanged():
    result = repair_assignment(
        nx.path_graph(4),
        {0: 0, 1: 0, 2: 1, 3: 1},
        dict.fromkeys(range(4), 1),
        pop_target=2,
        epsilon=0,
    )
    assert result.solver_calls == 0
    assert result.population_moved == 0


def test_shell_budget():
    with pytest.raises(RepairExhausted):
        repair_assignment(
            nx.path_graph(5),
            {0: 0, 1: 0, 2: 1, 3: 1, 4: 0},
            dict.fromkeys(range(5), 1),
            pop_target=2.5,
            epsilon=0.2,
            max_shell_nodes=1,
        )


@pytest.mark.parametrize(
    "status, error", [(1, RepairExhausted), (2, RepairInfeasible), (4, RepairError)]
)
def test_solver_termination_status(status, error):
    with patch(
        "gerrytools.plan_repair.milp.milp",
        return_value=SimpleNamespace(status=status, success=False, message="test termination"),
    ):
        with pytest.raises(error):
            repair_assignment(
                nx.path_graph(5),
                {0: 0, 1: 0, 2: 1, 3: 1, 4: 0},
                dict.fromkeys(range(5), 1),
                pop_target=2.5,
                epsilon=0.2,
            )


@pytest.mark.parametrize("value", [float("nan"), -1, 1.5, "ten", None, True])
def test_invalid_population(value):
    with pytest.raises(RepairError):
        repair_assignment(
            nx.path_graph(2), {0: 0, 1: 1}, {0: value, 1: 1}, pop_target=1, epsilon=0.2
        )


@pytest.mark.parametrize("weighted", [False, True])
def test_exact_against_enumeration_of_same_fixed_nodes(weighted):
    rng = random.Random(20261201)
    checked = 0
    for _ in range(40):
        graph = nx.gnp_random_graph(6, 0.45, seed=rng)
        if not nx.is_connected(graph):
            continue
        labels = [0, 0, 1, 1, 2, 2]
        rng.shuffle(labels)
        original = dict(enumerate(labels))
        pop = dict.fromkeys(graph, 1)
        if weighted:
            for d, values in enumerate(((1, 5), (2, 4), (3, 3))):
                pop.update(zip((n for n in graph if original[n] == d), values))
        target = 6 if weighted else 2
        shell = _candidate_nodes(graph, original, pop, 1)
        nodes = [n for n in graph if n in shell]
        best = None
        for labels in itertools.product(range(3), repeat=len(nodes)):
            candidate = original | dict(zip(nodes, labels))
            if any(sum(pop[n] for n in graph if candidate[n] == d) != target for d in range(3)):
                continue
            if not all(
                nx.is_connected(graph.subgraph(n for n in graph if candidate[n] == d))
                for d in range(3)
            ):
                continue
            moved = (
                sum(pop[n] for n in graph if candidate[n] != original[n]),
                sum(candidate[n] != original[n] for n in graph),
            )
            best = moved if best is None else min(best, moved)
        if best is None:
            with pytest.raises(RepairInfeasible):
                repair_assignment(graph, original, pop, pop_target=target, epsilon=0)
        else:
            result = repair_assignment(graph, original, pop, pop_target=target, epsilon=0)
            assert (result.population_moved, len(result.changed_nodes)) == best
            assert not result.fixed_nodes & result.movable_nodes
            assert result.fixed_nodes | result.movable_nodes == set(graph)
            assert all(result.assignment[n] == original[n] for n in graph if n not in shell)
        checked += 1
    assert checked >= 20


def test_ring_is_exactly_one_simultaneous_hop():
    graph = nx.path_graph(14)
    assignment = {n: int(n >= 7) for n in graph}
    pop = dict.fromkeys(graph, 1)
    assert _candidate_nodes(graph, assignment, pop, 0) == {6, 7}
    assert _candidate_nodes(graph, assignment, pop, 1) == {5, 6, 7, 8}


def test_zero_population_fragment_still_counts_as_changed_node():
    result = repair_assignment(
        nx.path_graph(5),
        {0: "a", 1: "a", 2: "b", 3: "b", 4: "a"},
        {0: 1, 1: 0, 2: 0, 3: 1, 4: 0},
        pop_target=1,
        epsilon=0,
    )
    assert result.population_moved == 0
    assert result.changed_nodes == {4}


def test_cut_round_limit_does_not_return_disconnected_incumbent():
    with pytest.raises(RepairExhausted):
        repair_assignment(
            nx.path_graph(5),
            {0: 0, 1: 0, 2: 1, 3: 1, 4: 0},
            dict.fromkeys(range(5), 1),
            pop_target=2.5,
            epsilon=0.2,
            max_solver_calls=1,
        )


def test_mixed_hashable_node_and_district_labels_and_input_preservation():
    graph = nx.relabel_nodes(
        nx.path_graph(5), {0: "left", 1: ("a", 1), 2: 10, 3: "right", 4: ("fragment",)}
    )
    nodes = list(graph)
    original = dict(
        zip(nodes, [("district", 1), ("district", 1), "other", "other", ("district", 1)])
    )
    pop = dict(zip(nodes, [10, 10, 10, 20, 10]))
    saved_edges, saved_original, saved_pop = list(graph.edges), dict(original), dict(pop)
    result = repair_assignment(graph, original, pop, pop_target=30, epsilon=0)
    assert result.population_moved == 20
    assert list(graph.edges) == saved_edges
    assert original == saved_original
    assert pop == saved_pop


@pytest.mark.parametrize(
    "graph", [nx.Graph(), nx.empty_graph(3), nx.DiGraph([(0, 1)]), nx.MultiGraph([(0, 1)])]
)
def test_invalid_graphs(graph):
    with pytest.raises(RepairError):
        repair_assignment(
            graph, dict.fromkeys(graph, 0), dict.fromkeys(graph, 1), pop_target=1, epsilon=0
        )


def test_real_solver_tiny_budget_is_exhaustion():
    with pytest.raises(RepairExhausted):
        repair_assignment(
            nx.path_graph(5),
            {0: 0, 1: 0, 2: 1, 3: 1, 4: 0},
            dict.fromkeys(range(5), 1),
            pop_target=2.5,
            epsilon=0.2,
            time_limit=1e-12,
        )


@pytest.mark.parametrize("scale", [1, 10**6, 10**9, 10**11])
def test_integer_population_scale(scale):
    result = repair_assignment(
        nx.path_graph(5),
        {0: "a", 1: "a", 2: "b", 3: "b", 4: "a"},
        {n: p * scale for n, p in enumerate([10, 10, 10, 20, 10])},
        pop_target=30 * scale,
        epsilon=0,
    )
    assert result.population_moved == 20 * scale
    assert len(result.changed_nodes) == 2


def test_articulation_bottleneck_is_proven_infeasible():
    # Three districts of two vertices cannot all connect on a six-vertex star:
    # only one district can contain the center.
    graph = nx.star_graph(5)
    with pytest.raises(RepairInfeasible):
        repair_assignment(
            graph, {n: n // 2 for n in graph}, dict.fromkeys(graph, 1), pop_target=2, epsilon=0
        )


def test_oversized_integer_objective_is_rejected():
    with pytest.raises(RepairError, match="numerical range"):
        repair_assignment(
            nx.path_graph(5),
            {0: 0, 1: 0, 2: 1, 3: 1, 4: 0},
            dict.fromkeys(range(5), 2**50),
            pop_target=2.5 * 2**50,
            epsilon=0.2,
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"pop_target": float("nan")},
        {"epsilon": -0.1},
        {"epsilon": 1},
        {"border_rings": -1},
        {"border_rings": True},
        {"max_solver_calls": 0},
        {"max_shell_nodes": 0},
        {"time_limit": 0},
        {"time_limit": float("inf")},
    ],
)
def test_invalid_model_options(overrides):
    options = {"pop_target": 2, "epsilon": 0} | overrides
    with pytest.raises(RepairError):
        repair_assignment(
            nx.path_graph(4), {0: 0, 1: 0, 2: 1, 3: 1}, dict.fromkeys(range(4), 1), **options
        )


def test_assignment_requires_complete_node_coverage():
    with pytest.raises(RepairError, match="cover graph nodes"):
        repair_assignment(
            nx.path_graph(4),
            {0: 0, 1: 0, 2: 1},
            dict.fromkeys(range(4), 1),
            pop_target=2,
            epsilon=0,
        )


def test_source_population_must_already_be_balanced():
    with pytest.raises(RepairError, match="already satisfy"):
        repair_assignment(
            nx.path_graph(4),
            {0: 0, 1: 0, 2: 0, 3: 1},
            dict.fromkeys(range(4), 1),
            pop_target=2,
            epsilon=0,
        )
