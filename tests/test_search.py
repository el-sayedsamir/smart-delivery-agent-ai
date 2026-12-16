"""Unit tests for BFS, UCS, and A* search algorithms."""

import math

from src.environment import DeliveryEnv, EnvConfig
from src.search import astar, bfs, euclidean_distance, manhattan_distance, ucs


def _assert_valid_path(env: DeliveryEnv, path: list, actions: list) -> None:
    """Verify path starts at Start, ends at Goal, avoids obstacles, and matches actions."""
    assert path[0] == env.start
    assert path[-1] == env.goal
    assert len(path) == len(actions) + 1

    env.reset()
    for idx, action in enumerate(actions):
        next_state, _, _, _, _ = env.step(action)
        assert not env.is_obstacle(next_state)
        assert next_state == path[idx + 1]


def test_all_search_algorithms_return_valid_paths_on_default_map() -> None:
    """BFS, UCS, and A* must all find valid paths on the default 5x5 map."""
    env = DeliveryEnv(EnvConfig(p_slip=0.0))
    for fn in (bfs, ucs, astar):
        result = fn(env)
        assert result.found is True
        assert result.expanded_nodes > 0
        assert result.execution_time >= 0.0
        _assert_valid_path(env, result.path, result.actions)


def test_bfs_minimizes_steps_while_ucs_and_astar_minimize_cost() -> None:
    """On a weighted map, BFS minimizes steps whereas UCS and A* minimize cost."""
    # Direct 2-step route through Traffic (cost = 5 + 1 = 6)
    # Alternative 4-step route through Normal cells (cost = 1 + 1 + 1 + 1 = 4)
    layout = (
        "STG",
        "...",
    )
    env = DeliveryEnv(EnvConfig(grid_layout=layout, p_slip=0.0))

    res_bfs = bfs(env)
    res_ucs = ucs(env)
    res_astar = astar(env)

    assert res_bfs.path_length == 2
    assert math.isclose(res_bfs.total_path_cost, 6.0)

    assert res_ucs.path_length == 4
    assert math.isclose(res_ucs.total_path_cost, 4.0)

    assert res_astar.path_length == 4
    assert math.isclose(res_astar.total_path_cost, 4.0)


def test_astar_matches_ucs_optimal_cost_on_default_map() -> None:
    """A* with Manhattan heuristic must match UCS optimal cost on the default 5x5 map."""
    env = DeliveryEnv(EnvConfig(p_slip=0.0))
    res_ucs = ucs(env)
    res_astar = astar(env)

    assert res_ucs.found and res_astar.found
    assert math.isclose(res_astar.total_path_cost, res_ucs.total_path_cost)


def test_manhattan_heuristic_is_admissible_for_all_states() -> None:
    """Manhattan distance must never overestimate the true optimal remaining cost."""
    base_env = DeliveryEnv(EnvConfig(p_slip=0.0))
    for state in base_env.get_traversable_states():
        # Build a temporary layout with Start placed at `state`
        if state == base_env.goal:
            assert manhattan_distance(state, base_env.goal) == 0.0
            continue

        grid_copy = [
            [cell if cell != "S" else "." for cell in row]
            for row in base_env.grid
        ]
        grid_copy[state[0]][state[1]] = "S"
        temp_layout = tuple("".join(row) for row in grid_copy)
        temp_env = DeliveryEnv(EnvConfig(grid_layout=temp_layout, p_slip=0.0))

        optimal = ucs(temp_env)
        assert optimal.found is True
        h_val = manhattan_distance(state, base_env.goal)
        assert h_val <= optimal.total_path_cost + 1e-9


def test_unreachable_goal_returns_not_found() -> None:
    """Search algorithms must cleanly report found=False when Goal is blocked."""
    layout = (
        "S#.",
        "##.",
        "..G",
    )
    env = DeliveryEnv(EnvConfig(grid_layout=layout, p_slip=0.0))
    for fn in (bfs, ucs, astar):
        result = fn(env)
        assert result.found is False
        assert result.path == []
        assert result.actions == []
        assert math.isinf(result.total_path_cost)


def test_euclidean_heuristic_is_admissible_and_dominated_by_manhattan() -> None:
    """A* with Euclidean heuristic finds optimal cost; Manhattan dominates it."""
    env = DeliveryEnv(EnvConfig(p_slip=0.0))
    res_man = astar(env, heuristic=manhattan_distance, algorithm_name="A* (Manhattan)")
    res_euc = astar(env, heuristic=euclidean_distance, algorithm_name="A* (Euclidean)")

    assert res_man.found and res_euc.found
    assert math.isclose(res_man.total_path_cost, res_euc.total_path_cost)
    assert res_man.expanded_nodes <= res_euc.expanded_nodes
    for state in env.get_traversable_states():
        assert euclidean_distance(state, env.goal) <= manhattan_distance(state, env.goal) + 1e-9