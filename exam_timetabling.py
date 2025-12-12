"""
Problem 2 (NP-Complete / NP-Hard):
----------------------------------
Real-world scenario: Exam timetabling at a university.

- Courses must be assigned to exam timeslots.
- If two courses share students, their exams cannot be at the same time.
- There is a fixed number of timeslots (e.g., 6).
Goal: Does there exist a conflict-free assignment of courses to timeslots?

Abstraction:
- Courses = vertices of a graph.
- Edge (i, j) exists if courses i and j share at least one common student.
- Assigning timeslots s(i) to each course i such that adjacent vertices get
  different timeslots is exactly graph coloring.
Graph coloring with k >= 3 colors is known to be NP-complete.

We do NOT try to solve this optimally (that would be exponential in general).
Instead, we implement a reasonable polynomial-time GREEDY heuristic:
- Order courses by degree (most constrained first).
- For each course, assign the lowest available timeslot that is not used by any
  neighbor.
- If no timeslot is available, mark course as unscheduled.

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
# Problem 2: NP-Complete — Exam Timetabling (Greedy Heuristic)
# =============================================================================


@dataclass
class ExamTimetablingInstance:
    """Container for a random exam timetabling instance."""
    num_courses: int
    conflict_adj: List[List[int]]  # adjacency list for conflict graph
    num_timeslots: int


def generate_exam_instance(
    num_courses: int,
    edge_prob: float = 0.03,
    num_timeslots: int = 6,
) -> ExamTimetablingInstance:
    """
    Generate a random conflict graph for exam timetabling.

    - Each of num_courses is a course.
    - For each pair (i, j), we add an undirected edge with probability edge_prob.
      This models "at least one shared student" between courses i and j.

    Edge cases:
    - If edge_prob = 0, there are no conflicts; any assignment is fine.
    - If edge_prob ~ 1, graph is almost complete; greedy algorithm will likely
      leave some courses unscheduled when k is small.
    """
    adj: List[List[int]] = [[] for _ in range(num_courses)]

    for i in range(num_courses):
        for j in range(i + 1, num_courses):
            if random.random() < edge_prob:
                adj[i].append(j)
                adj[j].append(i)

    return ExamTimetablingInstance(
        num_courses=num_courses,
        conflict_adj=adj,
        num_timeslots=num_timeslots,
    )


def greedy_largest_degree_first(inst: ExamTimetablingInstance) -> List[int]:
    """
    Greedy largest-degree-first exam scheduling heuristic.

    Representation:
        - Courses are 0..(n-1).
        - timeslot[c] = t in {1..k} if course c uses slot t;
                        -1 if unscheduled (no free slot).

    Algorithm:
        1. Sort courses by decreasing degree in the conflict graph.
        2. For each course in this order:
           - Collect timeslots used by its neighbors.
           - Pick the smallest available timeslot not used by neighbors.
           - If none available, leave course as unscheduled (-1).

    This does NOT guarantee an optimal schedule (the problem is NP-complete),
    but runs in polynomial time and often performs reasonably in practice.
    """
    n = inst.num_courses
    k = inst.num_timeslots
    adj = inst.conflict_adj

    # Pair (degree, course_index) for sorting
    degrees = [(len(adj[i]), i) for i in range(n)]
    order = [idx for _, idx in sorted(degrees, reverse=True)]

    timeslot = [-1] * n

    for course in order:
        # Gather forbidden slots from neighbors
        forbidden = set()
        for neighbor in adj[course]:
            if timeslot[neighbor] != -1:
                forbidden.add(timeslot[neighbor])

        # Assign smallest available timeslot not in forbidden
        chosen = -1
        for t in range(1, k + 1):
            if t not in forbidden:
                chosen = t
                break

        timeslot[course] = chosen  # may be -1 if no slot is free

    return timeslot


def check_timetable_validity(inst: ExamTimetablingInstance, timeslot: List[int]) -> bool:
    """
    Verify that the timetable respects conflict constraints:
    - For every conflict edge (i, j), either:
      * one of them is unscheduled, or
      * they are scheduled at different timeslots.

    This is mainly a debugging aid; the greedy algorithm should never
    violate a constraint for pairs that are actually assigned.
    """
    adj = inst.conflict_adj
    n = inst.num_courses

    for i in range(n):
        for j in adj[i]:
            if j <= i:
                continue  # avoid double-checking edges
            if timeslot[i] != -1 and timeslot[j] != -1 and timeslot[i] == timeslot[j]:
                return False
    return True


def experiment_exam_timetabling_runtime() -> None:
    """
    Run a scaling experiment for exam timetabling, measuring:
    - runtime as a function of number of courses,
    - number of unscheduled courses for a fixed number of timeslots.
    """
    random.seed(123)

    course_sizes = [200, 400, 600, 800, 1000]
    times: List[float] = []
    unscheduled: List[int] = []

    for n in course_sizes:
        inst = generate_exam_instance(
            num_courses=n,
            edge_prob=0.03,
            num_timeslots=6,
        )

        t0 = time.perf_counter()
        ts = greedy_largest_degree_first(inst)
        t1 = time.perf_counter()

        elapsed = t1 - t0
        times.append(elapsed)

        num_unsched = sum(1 for x in ts if x == -1)
        unscheduled.append(num_unsched)
        ok = check_timetable_validity(inst, ts)

        print(
            f"[Timetable] n={n:4d} | unscheduled={num_unsched:3d} "
            f"| valid={ok} | time={elapsed:.5f} s"
        )

    # Plot runtime vs n
    plt.figure(figsize=(7, 5))
    plt.plot(course_sizes, times, marker="o")
    plt.xlabel("Number of courses")
    plt.ylabel("Runtime (seconds)")
    plt.title("Greedy Exam Timetabling Runtime Scaling")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("timetable_runtime.png", dpi=200)

    # Plot unscheduled courses vs n
    plt.figure(figsize=(7, 5))
    plt.plot(course_sizes, unscheduled, marker="o")
    plt.xlabel("Number of courses")
    plt.ylabel("Unscheduled courses")
    plt.title("Greedy Heuristic Performance vs Problem Size")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("timetable_unscheduled.png", dpi=200)

    print("Saved plots: timetable_runtime.png, timetable_unscheduled.png\n")


# =============================================================================
# Main driver: run both experiments when executed as a script
# =============================================================================

if __name__ == "__main__":

    print("=== Problem 2: Exam Timetabling Greedy Experiments ===")
    experiment_exam_timetabling_runtime()
