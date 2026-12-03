"""Reproduce local repair on a GerryChain adjacency JSON without loading GerryChain.

Run from the repository root with PYTHONPATH=. and pass a local graph path.
Outputs JSON containing file/code hashes and the complete assignment changes.
"""

import argparse
import hashlib
import inspect
import json
import platform
from pathlib import Path

import networkx as nx
import scipy

from gerrytools.plan_repair import repair_assignment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph", type=Path)
    parser.add_argument("--assignment-col", default="CONG_DIST")
    parser.add_argument("--population-col", default="total_pop_20")
    parser.add_argument("--epsilon", type=float, default=0.02)
    parser.add_argument("--border-rings", type=int, default=1)
    parser.add_argument("--time-limit", type=float, default=60)
    args = parser.parse_args()
    raw = args.graph.read_bytes()
    graph = nx.adjacency_graph(json.loads(raw))
    assignment = nx.get_node_attributes(graph, args.assignment_col)
    populations = nx.get_node_attributes(graph, args.population_col)
    target = sum(populations.values()) / len(set(assignment.values()))
    result = repair_assignment(
        graph,
        assignment,
        populations,
        pop_target=target,
        epsilon=args.epsilon,
        border_rings=args.border_rings,
        time_limit=args.time_limit,
    )
    print(
        json.dumps(
            {
                "input": str(args.graph.resolve()),
                "input_sha256": hashlib.sha256(raw).hexdigest(),
                "solver_source_sha256": hashlib.sha256(
                    Path(inspect.getfile(repair_assignment)).read_bytes()
                ).hexdigest(),
                "python": platform.python_version(),
                "scipy": scipy.__version__,
                "networkx": nx.__version__,
                "assignment_col": args.assignment_col,
                "population_col": args.population_col,
                "pop_target": target,
                "epsilon": args.epsilon,
                "border_rings": args.border_rings,
                "time_limit": args.time_limit,
                "shell_size": len(result.movable_nodes),
                "population_moved": result.population_moved,
                "solver_calls": result.solver_calls,
                "connectivity_cuts": result.connectivity_cuts,
                "elapsed_seconds": result.elapsed_seconds,
                "populations_before": result.populations_before,
                "populations_after": result.populations_after,
                "moves": [
                    {
                        "node": n,
                        "source": assignment[n],
                        "destination": result.assignment[n],
                        "population": populations[n],
                    }
                    for n in graph
                    if n in result.changed_nodes
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
