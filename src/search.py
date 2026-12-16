"""Classical graph search algorithms: BFS, UCS, and A*.

All algorithms operate on DeliveryEnv's deterministic graph model,
track true node expansions (excluding stale priority-queue entries),
and return both state paths and open-loop action sequences.
"""

from __future__ import annotations

import heapq
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Set, Tuple

from src.environment import Action, DeliveryEnv, State

HeuristicFn = Callable[[State, State], float]


@dataclass(frozen=True)
class SearchResult:
    """Container for Classical Search outputs and performance metrics."""

    algorithm: str
    found: bool
    path: List[State]
    actions: List[Action]
    expanded_nodes: int
    path_length: int
    total_path_cost: float
    execution_time: float


def manhattan_distance(state: State, goal: State) -> float:
    """Admissible baseline heuristic for 4-directional movement (min cost = 1)."""
    return float(abs(state[0] - goal[0]) + abs(state[1] - goal[1]))

def euclidean_distance(state: State, goal: State) -> float:
    """Admissible Euclidean heuristic (always <= Manhattan on a 4-direction grid)."""
    return float(math.hypot(state[0] - goal[0], state[1] - goal[1]))

def _reconstruct_path(
    came_from: Dict[State, Tuple[Optional[State], Optional[Action]]],
    goal: State,
) -> Tuple[List[State], List[Action]]:
    """Reconstruct state path and action sequence from parent pointers."""
    path: List[State] = []
    actions: List[Action] = []
    current: Optional[State] = goal

    while current is not None:
        path.append(current)
        parent, action = came_from[current]
        if action is not None:
            actions.append(action)
        current = parent

    path.reverse()
    actions.reverse()
    return path, actions


def _compute_path_cost(env: DeliveryEnv, path: List[State]) -> float:
    """Sum positive destination-cell costs along a path (Start is not charged)."""
    return sum(
        env.get_step_cost(path[i], path[i + 1]) for i in range(len(path) - 1)
    )


def bfs(env: DeliveryEnv) -> SearchResult:
    """Breadth-First Search minimizing the number of moves (unweighted)."""
    start_time = time.perf_counter()
    start = env.start
    goal = env.goal

    if start == goal:
        return SearchResult(
            algorithm="BFS",
            found=True,
            path=[start],
            actions=[],
            expanded_nodes=0,
            path_length=0,
            total_path_cost=0.0,
            execution_time=time.perf_counter() - start_time,
        )

    frontier: deque[State] = deque([start])
    visited: Set[State] = {start}
    came_from: Dict[State, Tuple[Optional[State], Optional[Action]]] = {
        start: (None, None)
    }
    expanded_nodes = 0

    while frontier:
        current = frontier.popleft()
        expanded_nodes += 1

        if current == goal:
            path, actions = _reconstruct_path(came_from, goal)
            return SearchResult(
                algorithm="BFS",
                found=True,
                path=path,
                actions=actions,
                expanded_nodes=expanded_nodes,
                path_length=len(actions),
                total_path_cost=_compute_path_cost(env, path),
                execution_time=time.perf_counter() - start_time,
            )

        for action, next_state, _ in env.get_neighbors(current):
            if next_state not in visited:
                visited.add(next_state)
                came_from[next_state] = (current, action)
                frontier.append(next_state)

    return SearchResult(
        algorithm="BFS",
        found=False,
        path=[],
        actions=[],
        expanded_nodes=expanded_nodes,
        path_length=0,
        total_path_cost=float("inf"),
        execution_time=time.perf_counter() - start_time,
    )


def ucs(env: DeliveryEnv) -> SearchResult:
    """Uniform-Cost Search minimizing total positive path cost."""
    start_time = time.perf_counter()
    start = env.start
    goal = env.goal

    # Priority queue entries: (g_cost, tie_breaker, state)
    tie_breaker = 0
    frontier: List[Tuple[float, int, State]] = [(0.0, tie_breaker, start)]
    best_cost: Dict[State, float] = {start: 0.0}
    came_from: Dict[State, Tuple[Optional[State], Optional[Action]]] = {
        start: (None, None)
    }
    closed: Set[State] = set()
    expanded_nodes = 0

    while frontier:
        g_cost, _, current = heapq.heappop(frontier)

        # Ignore stale priority-queue entries
        if current in closed:
            continue

        closed.add(current)
        expanded_nodes += 1

        if current == goal:
            path, actions = _reconstruct_path(came_from, goal)
            return SearchResult(
                algorithm="UCS",
                found=True,
                path=path,
                actions=actions,
                expanded_nodes=expanded_nodes,
                path_length=len(actions),
                total_path_cost=g_cost,
                execution_time=time.perf_counter() - start_time,
            )

        for action, next_state, step_cost in env.get_neighbors(current):
            if next_state in closed:
                continue
            new_cost = g_cost + step_cost
            if new_cost < best_cost.get(next_state, float("inf")):
                best_cost[next_state] = new_cost
                came_from[next_state] = (current, action)
                tie_breaker += 1
                heapq.heappush(frontier, (new_cost, tie_breaker, next_state))

    return SearchResult(
        algorithm="UCS",
        found=False,
        path=[],
        actions=[],
        expanded_nodes=expanded_nodes,
        path_length=0,
        total_path_cost=float("inf"),
        execution_time=time.perf_counter() - start_time,
    )


def astar(
    env: DeliveryEnv,
    heuristic: HeuristicFn = manhattan_distance,
    algorithm_name: str = "A*",
) -> SearchResult:
    """A* Search minimizing total positive path cost using an admissible heuristic."""
    start_time = time.perf_counter()
    start = env.start
    goal = env.goal

    # Priority queue entries: (f_cost, g_cost, tie_breaker, state)
    tie_breaker = 0
    h_start = heuristic(start, goal)
    frontier: List[Tuple[float, float, int, State]] = [
        (h_start, 0.0, tie_breaker, start)
    ]
    best_cost: Dict[State, float] = {start: 0.0}
    came_from: Dict[State, Tuple[Optional[State], Optional[Action]]] = {
        start: (None, None)
    }
    closed: Set[State] = set()
    expanded_nodes = 0

    while frontier:
        _, g_cost, _, current = heapq.heappop(frontier)

        # Ignore stale priority-queue entries
        if current in closed:
            continue

        closed.add(current)
        expanded_nodes += 1

        if current == goal:
            path, actions = _reconstruct_path(came_from, goal)
            return SearchResult(
                algorithm=algorithm_name,
                found=True,
                path=path,
                actions=actions,
                expanded_nodes=expanded_nodes,
                path_length=len(actions),
                total_path_cost=g_cost,
                execution_time=time.perf_counter() - start_time,
            )

        for action, next_state, step_cost in env.get_neighbors(current):
            if next_state in closed:
                continue
            new_cost = g_cost + step_cost
            if new_cost < best_cost.get(next_state, float("inf")):
                best_cost[next_state] = new_cost
                came_from[next_state] = (current, action)
                f_cost = new_cost + heuristic(next_state, goal)
                tie_breaker += 1
                heapq.heappush(frontier, (f_cost, new_cost, tie_breaker, next_state))

    return SearchResult(
        algorithm=algorithm_name,
        found=False,
        path=[],
        actions=[],
        expanded_nodes=expanded_nodes,
        path_length=0,
        total_path_cost=float("inf"),
        execution_time=time.perf_counter() - start_time,
    )