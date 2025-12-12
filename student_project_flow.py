"""
Problem 1 (Network Flow):
-------------------------
Real-world scenario: Student–project allocation in a university department.

- Each student wants to work on a capstone project.
- Each project can host only a limited number of students (capacity).
- Each student is only eligible for a subset of projects (based on prerequisites, skills, etc.).
Goal: Assign as many students as possible to projects they are eligible for,
      without violating project capacities.

Abstraction:
- Students = left side of a bipartite graph.
- Projects = right side.
- Edge (student, project) exists if the student is eligible for that project.
- Each project node has capacity C_j (how many students it can host).
We want a maximum cardinality "bipartite b-matching".

Reduction to Network Flow:
- Create a source node SRC and sink node SNK.
- Add edge SRC -> student_i with capacity 1 (each student can take at most 1 project).
- Add edge student_i -> project_j with capacity 1 for each eligibility edge.
- Add edge project_j -> SNK with capacity = capacity of project_j.
Any integral max-flow gives a feasible assignment.
The flow value is the number of matched students.

BONUS:
------
This file also includes experimental routines that:
- Generate random instances of the problem.
- Measure runtime as the size grows.
- Save plots (PNG) for inclusion in the report.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import networkx as nx


# =============================================================================
# Problem 1: Network Flow — Student–Project Assignment
# =============================================================================


@dataclass
class StudentProjectInstance:
    """Container for a random student–project assignment instance."""
    students: List[str]
    projects: List[str]
    capacities: Dict[str, int]              # project_id -> capacity
    eligibility: List[Tuple[str, str]]      # list of (student, project) pairs


def generate_student_project_instance(
    num_students: int,
    num_projects: int,
    edge_prob: float = 0.15,
    max_capacity: int = 5,
) -> StudentProjectInstance:
    """
    Generate a random instance of the student–project allocation problem.

    Edge cases:
    - Works even if num_students or num_projects is 0.
    - If edge_prob is very small, some students may have no eligible project
      (they simply remain unassigned).
    - Project capacities can be 1 or more, capped by max_capacity.
    """
    students = [f"S{i}" for i in range(num_students)]
    projects = [f"P{j}" for j in range(num_projects)]

    # Ensure capacities are at least 1, unless num_projects == 0
    capacities: Dict[str, int] = {}
    for p in projects:
        capacities[p] = random.randint(1, max_capacity)

    eligibility: List[Tuple[str, str]] = []
    for s in students:
        for p in projects:
            if random.random() < edge_prob:
                eligibility.append((s, p))

    return StudentProjectInstance(
        students=students,
        projects=projects,
        capacities=capacities,
        eligibility=eligibility,
    )


def build_flow_network(inst: StudentProjectInstance) -> Tuple[nx.DiGraph, str, str]:
    """
    Build the flow network corresponding to the instance.

    Construction:
        SRC -> student (capacity 1)
        student -> project (capacity 1)  for each eligibility edge
        project -> SNK (capacity = project capacity)

    Returns:
        G   : networkx.DiGraph
        SRC : source node label
        SNK : sink node label
    """
    G = nx.DiGraph()
    SRC, SNK = "SRC", "SNK"

    # Source to students
    for s in inst.students:
        G.add_edge(SRC, s, capacity=1)

    # Students to projects
    for s, p in inst.eligibility:
        if s in inst.students and p in inst.projects:
            G.add_edge(s, p, capacity=1)

    # Projects to sink
    for p in inst.projects:
        cap = inst.capacities.get(p, 0)
        if cap > 0:
            G.add_edge(p, SNK, capacity=cap)
        # if cap == 0, project is effectively unusable

    return G, SRC, SNK


def solve_student_project(inst: StudentProjectInstance) -> Tuple[int, List[Tuple[str, str]], float]:
    """
    Solve the student–project assignment via max-flow.

    Returns:
        flow_value : number of students assigned
        assignment : list of (student, project) pairs
        elapsed    : time taken in seconds
    """
    G, SRC, SNK = build_flow_network(inst)

    # run max-flow
    t0 = time.perf_counter()
    flow_value, flow_dict = nx.maximum_flow(G, SRC, SNK)
    t1 = time.perf_counter()

    assignment: List[Tuple[str, str]] = []
    for s in inst.students:
        if s not in flow_dict:
            continue
        for p, f in flow_dict[s].items():
            if f == 1 and p in inst.projects:
                assignment.append((s, p))

    return flow_value, assignment, (t1 - t0)


def check_assignment_validity(inst: StudentProjectInstance, assignment: List[Tuple[str, str]]) -> bool:
    """
    Sanity-check the assignment produced by the flow solver.

    Conditions checked:
    - Each student appears in at most one pair.
    - No project exceeds its capacity.
    - Every assigned pair (s, p) was an eligible pair.
    """
    assigned_students = set()
    project_load: Dict[str, int] = {p: 0 for p in inst.projects}
    eligible_set = set(inst.eligibility)

    for s, p in assignment:
        # Must be eligible
        if (s, p) not in eligible_set:
            return False

        # Each student at most once
        if s in assigned_students:
            return False
        assigned_students.add(s)

        # Project load within capacity
        if p not in project_load:
            return False
        project_load[p] += 1
        if project_load[p] > inst.capacities.get(p, 0):
            return False

    return True


def experiment_student_project_runtime() -> None:
    """
    Run a scaling experiment for the student–project problem and
    produce runtime plots versus n and n log n.
    """
    random.seed(42)

    # choose a set of sizes (number of students); num_projects scales with it
    student_sizes = [200, 400, 600, 800, 1000, 1200]
    times: List[float] = []
    matches: List[int] = []

    for n in student_sizes:
        inst = generate_student_project_instance(
            num_students=n,
            num_projects=max(1, n // 5),
            edge_prob=0.10,
            max_capacity=5,
        )

        flow_value, assignment, elapsed = solve_student_project(inst)
        ok = check_assignment_validity(inst, assignment)

        print(f"[Flow] n={n:4d} | matched={flow_value:4d} | ok={ok} | time={elapsed:.5f} s")
        times.append(elapsed)
        matches.append(flow_value)

    # Prepare n log n curve for comparison (scaled to match magnitude)
    nlogn = [n * math.log2(n) for n in student_sizes]
    scale = times[-1] / nlogn[-1] if nlogn[-1] > 0 else 1.0
    scaled_nlogn = [scale * x for x in nlogn]

    plt.figure(figsize=(7, 5))
    plt.plot(student_sizes, times, marker="o", label="Measured time")
    plt.plot(student_sizes, scaled_nlogn, linestyle="--", label="Scaled n log n")
    plt.xlabel("Number of students")
    plt.ylabel("Runtime (seconds)")
    plt.title("Student–Project Max-Flow Runtime Scaling")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("flow_runtime_scaling.png", dpi=200)

    plt.figure(figsize=(7, 5))
    plt.plot(student_sizes, matches, marker="o")
    plt.xlabel("Number of students")
    plt.ylabel("Number of students assigned")
    plt.title("Max-Flow Assignment Quality vs Problem Size")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("flow_assignments.png", dpi=200)

    print("Saved plots: flow_runtime_scaling.png, flow_assignments.png\n")


# =============================================================================
# Main driver: run both experiments when executed as a script
# =============================================================================

if __name__ == "__main__":
    print("=== Problem 1: Student–Project Max-Flow Experiments ===")
    experiment_student_project_runtime()