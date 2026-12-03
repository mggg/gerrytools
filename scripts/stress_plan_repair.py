"""Deterministic independent-oracle and scaling checks for plan repair.

Run with PYTHONPATH=. python scripts/stress_plan_repair.py. Results are JSON;
errors and mismatches cause a nonzero exit. Resource exhaustion in scaling
cases is recorded separately from incorrect output.
"""

import argparse
import hashlib
import inspect
import itertools
import json
import platform
import random
from collections import Counter
from pathlib import Path
from time import monotonic

import networkx as nx
import scipy

from gerrytools.plan_repair import RepairExhausted, RepairInfeasible, repair_assignment
from gerrytools.plan_repair.milp import _candidate_nodes


def oracle(graph, original, populations, shell, target, epsilon):
    """Enumerate every labeling of the shell; use independently tabulated masks."""
    nodes = list(graph)
    rank = {node: i for i, node in enumerate(nodes)}
    parts = tuple(dict.fromkeys(original.values()))
    lower, upper = target * (1 - epsilon), target * (1 + epsilon)
    valid_masks = set()
    for bits in range(1, 1 << len(nodes)):
        subset = [n for n in nodes if bits & (1 << rank[n])]
        if lower <= sum(populations[n] for n in subset) <= upper:
            if nx.is_connected(graph.subgraph(subset)):
                valid_masks.add(bits)
    movable = [n for n in nodes if n in shell]
    fixed_masks = {
        d: sum(1 << rank[n] for n in nodes if n not in shell and original[n] == d) for d in parts
    }
    best = None
    for labels in itertools.product(parts, repeat=len(movable)):
        masks = dict(fixed_masks)
        score = [0, 0]
        for node, district in zip(movable, labels):
            masks[district] |= 1 << rank[node]
            if original[node] != district:
                score[0] += populations[node]
                score[1] += 1
        score = tuple(score)
        if all(mask in valid_masks for mask in masks.values()) and (best is None or score < best):
            best = score
    return best


def small_cases(count, seed):
    rng = random.Random(seed)
    counts = Counter()
    started = monotonic()
    for case in range(count):
        size = rng.randrange(5, 9)
        parts = rng.choice((2, 3, 4))
        # A spanning path guarantees graph connectivity; add random edges.
        graph = nx.path_graph(size)
        graph.add_edges_from((u, v) for u in graph for v in graph if u < v and rng.random() < 0.17)
        labels = list(range(parts)) + [rng.randrange(parts) for _ in range(size - parts)]
        rng.shuffle(labels)
        original = dict(enumerate(labels))
        populations = {n: rng.randrange(0, 11) for n in graph}
        # Guarantee positive source district totals, retaining other zero-pop nodes.
        for d in range(parts):
            node = next(n for n in graph if original[n] == d)
            populations[node] += 10
        target = sum(populations.values()) / parts
        deviation = max(
            abs(sum(populations[n] for n in graph if original[n] == d) / target - 1)
            for d in range(parts)
        )
        if deviation >= 0.95:
            counts["skipped_input_imbalance"] += 1
            continue
        epsilon = min(0.99, deviation + 0.005)
        rings = case % 3
        shell = _candidate_nodes(graph, original, populations, rings)
        expected = oracle(graph, original, populations, shell, target, epsilon)
        counts["checked"] += 1
        try:
            result = repair_assignment(
                graph,
                original,
                populations,
                pop_target=target,
                epsilon=epsilon,
                border_rings=rings,
                time_limit=10,
                max_solver_calls=1000,
            )
        except RepairInfeasible:
            assert expected is None, (case, "false infeasibility", expected)
            counts["proven_infeasible"] += 1
            continue
        except Exception as error:
            raise AssertionError(
                (case, list(graph.edges), original, populations, rings, str(error))
            ) from error
        actual = (result.population_moved, len(result.changed_nodes))
        assert actual == expected, (case, "objective mismatch", expected, actual)
        assert all(result.assignment[n] == original[n] for n in graph if n not in shell)
        assert set(result.assignment) == set(graph)
        assert result.fixed_nodes.isdisjoint(result.movable_nodes)
        assert result.fixed_nodes | result.movable_nodes == set(graph)
        assert all(
            nx.is_connected(graph.subgraph(n for n in graph if result.assignment[n] == d))
            for d in range(parts)
        )
        counts["optimal"] += 1
        counts["multi_solve_cases"] += int(result.solver_calls > 1)
        counts["cases_with_zero_population"] += int(0 in populations.values())
    return {**counts, "seconds": monotonic() - started}


def larger_cases(time_limit=5):
    results = []
    for side, parts, swaps in (
        (12, 3, 1),
        (20, 4, 1),
        (32, 4, 1),
        (32, 8, 1),
        (20, 4, 12),
        (20, 4, 50),
        (28, 28, 1),
    ):
        graph = nx.grid_2d_graph(side, side)
        original = {(x, y): x * parts // side for x, y in graph}
        witness = dict(original)
        left, right = (1, 1), (side - 2, side - 2)
        original[left], original[right] = original[right], original[left]
        rng = random.Random(20261201)
        for _ in range(swaps - 1):
            left, right = rng.sample(list(graph), 2)
            original[left], original[right] = original[right], original[left]
        pop = dict.fromkeys(graph, 1)
        shell = _candidate_nodes(graph, original, pop, 1)
        assert all(original[n] == witness[n] for n in graph if n not in shell)
        record = {
            "nodes": len(graph),
            "districts": parts,
            "time_limit": time_limit,
            "shell": len(shell),
            "swaps": swaps,
        }
        started = monotonic()
        try:
            r = repair_assignment(
                graph,
                original,
                pop,
                pop_target=len(graph) / parts,
                epsilon=0,
                time_limit=time_limit,
            )
            record.update(
                status="optimal",
                population_moved=r.population_moved,
                changed_nodes=len(r.changed_nodes),
                solver_calls=r.solver_calls,
                connectivity_cuts=r.connectivity_cuts,
            )
        except RepairExhausted as error:
            record.update(status="exhausted", detail=str(error))
        except RepairInfeasible:
            # Swapping the two units back is feasible unless frozen by the shell.
            raise AssertionError("unexpected infeasibility on known-feasible grid")
        record["seconds"] = monotonic() - started
        results.append(record)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--grid-time-limit", type=float, default=5)
    args = parser.parse_args()
    print(
        json.dumps(
            {
                "seed": args.seed,
                "attempts": args.cases,
                "python": platform.python_version(),
                "scipy": scipy.__version__,
                "networkx": nx.__version__,
                "source_sha256": hashlib.sha256(
                    Path(inspect.getfile(repair_assignment)).read_bytes()
                ).hexdigest(),
                "exhaustive": small_cases(args.cases, args.seed),
                "grids": larger_cases(args.grid_time_limit),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
