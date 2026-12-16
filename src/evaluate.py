"""Reproducible benchmarking, metric aggregation, and Matplotlib visualizations.

Runs deterministic (p_slip=0.0) and stochastic (p_slip=0.20, 200 rollouts)
experiments across Classical Search (BFS, UCS, A* Manhattan, A* Euclidean),
MDP Planning (Value Iteration, Policy Iteration), and Reinforcement Learning
(Q-Learning, SARSA + 5-seed robustness check), then exports raw rollouts,
summary tables, and publication-ready figures.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.environment import ACTION_ARROWS, Action, CellType, DeliveryEnv, EnvConfig, State
from src.mdp import MDPResult, format_value_and_policy, policy_iteration, value_iteration
from src.rl import RLConfig, RLResult, q_learning, sarsa
from src.search import SearchResult, astar, bfs, euclidean_distance, manhattan_distance, ucs

RESULTS_DIR = Path("results")
RAW_DIR = RESULTS_DIR / "raw"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"

DEFAULT_STOCHASTIC_SLIP = 0.20
DEFAULT_NUM_ROLLOUTS = 200
BASE_EVAL_SEED = 1000
MDP_GAMMA = 0.90
MDP_THETA = 1e-4
RL_ROBUSTNESS_SEEDS: Tuple[int, ...] = (42, 43, 44, 45, 46)


@dataclass(frozen=True)
class RolloutRecord:
    """Metrics recorded from a single evaluation episode."""

    scenario: str
    algorithm: str
    rollout_id: int
    seed: int
    success: int
    total_reward: float
    total_cost: float
    steps: int
    hazard_entries: int


def evaluate_open_loop_actions(
    env: DeliveryEnv,
    actions: List[Action],
    scenario: str,
    algorithm: str,
    num_rollouts: int,
    base_seed: int = BASE_EVAL_SEED,
) -> Tuple[List[RolloutRecord], float]:
    """Evaluate a fixed open-loop search action sequence without replanning."""
    start_time = time.perf_counter()
    records: List[RolloutRecord] = []

    for i in range(num_rollouts):
        seed = base_seed + i
        env.reset(seed=seed)
        total_reward = 0.0
        total_cost = 0.0
        steps = 0
        hazards = 0
        reached_goal = False

        for action in actions:
            _, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            total_cost += float(info["step_cost"])
            steps += 1
            if info["entered_hazard"]:
                hazards += 1
            if terminated:
                reached_goal = True
                break
            if truncated:
                break

        records.append(
            RolloutRecord(
                scenario=scenario,
                algorithm=algorithm,
                rollout_id=i,
                seed=seed,
                success=int(reached_goal),
                total_reward=total_reward,
                total_cost=total_cost,
                steps=steps,
                hazard_entries=hazards,
            )
        )

    eval_time = time.perf_counter() - start_time
    return records, eval_time


def evaluate_policy(
    env: DeliveryEnv,
    policy: Dict[State, Action],
    scenario: str,
    algorithm: str,
    num_rollouts: int,
    base_seed: int = BASE_EVAL_SEED,
) -> Tuple[List[RolloutRecord], float]:
    """Evaluate a closed-loop greedy policy (epsilon = 0) over fixed seeds."""
    start_time = time.perf_counter()
    records: List[RolloutRecord] = []

    for i in range(num_rollouts):
        seed = base_seed + i
        state = env.reset(seed=seed)
        total_reward = 0.0
        total_cost = 0.0
        steps = 0
        hazards = 0
        reached_goal = False

        while True:
            action = policy[state]
            next_state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            total_cost += float(info["step_cost"])
            steps += 1
            if info["entered_hazard"]:
                hazards += 1
            state = next_state
            if terminated:
                reached_goal = True
                break
            if truncated:
                break

        records.append(
            RolloutRecord(
                scenario=scenario,
                algorithm=algorithm,
                rollout_id=i,
                seed=seed,
                success=int(reached_goal),
                total_reward=total_reward,
                total_cost=total_cost,
                steps=steps,
                hazard_entries=hazards,
            )
        )

    eval_time = time.perf_counter() - start_time
    return records, eval_time


def trace_deterministic_policy_path(
    env: DeliveryEnv, policy: Dict[State, Action]
) -> List[State]:
    """Trace a deterministic trajectory from Start under a closed-loop policy."""
    state = env.reset(seed=BASE_EVAL_SEED)
    path: List[State] = [state]
    for _ in range(env.config.max_steps):
        if env.is_terminal(state):
            break
        action = policy[state]
        state, _, terminated, truncated, _ = env.step(action)
        path.append(state)
        if terminated or truncated:
            break
    return path


def _summarize_records(
    records: List[RolloutRecord],
    eval_time_sec: float,
    planning_time_sec: Optional[float] = None,
    training_time_sec: Optional[float] = None,
    expanded_nodes: Optional[int] = None,
    mdp_iterations: Optional[int] = None,
    mdp_state_updates: Optional[int] = None,
    rl_episodes: Optional[int] = None,
) -> Dict[str, object]:
    """Aggregate rollout records into a summary row with separate timing/compute columns."""
    df = pd.DataFrame([r.__dict__ for r in records])
    return {
        "Scenario": records[0].scenario,
        "Algorithm": records[0].algorithm,
        "Rollouts": len(records),
        "Success Rate": round(float(df["success"].mean()), 4),
        "Avg Reward": round(float(df["total_reward"].mean()), 2),
        "Reward Std": round(float(df["total_reward"].std(ddof=0)), 2),
        "Avg Cost": round(float(df["total_cost"].mean()), 2),
        "Cost Std": round(float(df["total_cost"].std(ddof=0)), 2),
        "Avg Steps": round(float(df["steps"].mean()), 2),
        "Steps Std": round(float(df["steps"].std(ddof=0)), 2),
        "Avg Hazard Entries": round(float(df["hazard_entries"].mean()), 3),
        "Expanded Nodes (Search)": expanded_nodes,
        "MDP Iterations": mdp_iterations,
        "MDP State Updates": mdp_state_updates,
        "RL Episodes": rl_episodes,
        "Planning Time (ms)": (
            round(planning_time_sec * 1000.0, 3)
            if planning_time_sec is not None
            else None
        ),
        "Training Time (ms)": (
            round(training_time_sec * 1000.0, 3)
            if training_time_sec is not None
            else None
        ),
        "Evaluation Time (ms)": round(eval_time_sec * 1000.0, 3),
    }


def _draw_base_grid(ax: plt.Axes, env: DeliveryEnv) -> None:
    """Render the colored Gridworld cells with cell labels."""
    color_map = {
        CellType.NORMAL: "#F8FAFC",
        CellType.TRAFFIC: "#FEF08A",
        CellType.HAZARD: "#FECACA",
        CellType.OBSTACLE: "#334155",
        CellType.START: "#BFDBFE",
        CellType.GOAL: "#BBF7D0",
    }
    label_map = {
        CellType.START: "S",
        CellType.GOAL: "G",
        CellType.TRAFFIC: "T",
        CellType.HAZARD: "!",
        CellType.OBSTACLE: "",
        CellType.NORMAL: "",
    }

    for r in range(env.rows):
        for c in range(env.cols):
            cell = env.cell_type((r, c))
            rect = patches.Rectangle(
                (c, r),
                1,
                1,
                facecolor=color_map[cell],
                edgecolor="#94A3B8",
                linewidth=1.2,
            )
            ax.add_patch(rect)
            text = label_map[cell]
            if text:
                text_color = "#B91C1C" if cell == CellType.HAZARD else "#0F172A"
                ax.text(
                    c + 0.5,
                    r + 0.5,
                    text,
                    ha="center",
                    va="center",
                    fontsize=13,
                    fontweight="bold",
                    color=text_color,
                )

    ax.set_xlim(0, env.cols)
    ax.set_ylim(env.rows, 0)
    ax.set_xticks(np.arange(env.cols) + 0.5)
    ax.set_xticklabels(range(env.cols))
    ax.set_yticks(np.arange(env.rows) + 0.5)
    ax.set_yticklabels(range(env.rows))
    ax.set_aspect("equal")


def plot_path_visualization(
    env: DeliveryEnv,
    search_results: Dict[str, SearchResult],
    mdp_det_path: List[State],
    output_path: Path,
) -> None:
    """Save side-by-side path comparison figure for deterministic planners."""
    panels = [
        ("BFS (Min Steps)", search_results["BFS"].path, "#2563EB"),
        ("UCS (Min Cost)", search_results["UCS"].path, "#7C3AED"),
        ("A* (Manhattan)", search_results["A* (Manhattan)"].path, "#059669"),
        ("MDP Value Iteration", mdp_det_path, "#D97706"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, (title, path, color) in zip(axes, panels):
        _draw_base_grid(ax, env)
        if path:
            xs = [c + 0.5 for _, c in path]
            ys = [r + 0.5 for r, _ in path]
            ax.plot(xs, ys, color=color, linewidth=3.0, marker="o", markersize=6, alpha=0.9)
        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Column")
    axes[0].set_ylabel("Row")

    fig.suptitle(
        "Deterministic Planned Paths on 5x5 Delivery Gridworld",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_value_function_heatmaps(
    env: DeliveryEnv,
    det_mdp: MDPResult,
    sto_mdp: MDPResult,
    output_path: Path,
) -> None:
    """Save Value Function heatmaps with greedy policy arrows for p_slip=0 vs p_slip=0.20."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.0))
    configs = [
        ("Deterministic MDP (p_slip = 0.00)", det_mdp),
        (f"Stochastic MDP (p_slip = {DEFAULT_STOCHASTIC_SLIP:.2f})", sto_mdp),
    ]

    all_vals = [
        v
        for res in (det_mdp, sto_mdp)
        for s, v in res.values.items()
        if not env.is_terminal(s)
    ]
    vmin, vmax = min(all_vals), max(all_vals)

    for ax, (title, res) in zip(axes, configs):
        grid_vals = np.full((env.rows, env.cols), np.nan, dtype=np.float64)
        for (r, c), val in res.values.items():
            grid_vals[r, c] = val

        cmap = plt.cm.YlGnBu.copy()
        cmap.set_bad(color="#334155")
        im = ax.imshow(grid_vals, cmap=cmap, vmin=vmin, vmax=vmax)

        for r in range(env.rows):
            for c in range(env.cols):
                s = (r, c)
                if env.is_obstacle(s):
                    ax.text(c, r, "#", ha="center", va="center", color="white", fontsize=12, fontweight="bold")
                elif env.is_terminal(s):
                    ax.text(c, r, "G\n0.0", ha="center", va="center", color="#0F172A", fontsize=10, fontweight="bold")
                else:
                    arrow = ACTION_ARROWS[res.policy[s]]
                    val = res.values[s]
                    norm_v = (val - vmin) / max(vmax - vmin, 1e-9)
                    txt_color = "white" if norm_v > 0.65 else "#0F172A"
                    cell_tag = " (!)" if env.cell_type(s) == CellType.HAZARD else ""
                    ax.text(
                        c,
                        r,
                        f"{arrow}{cell_tag}\n{val:.1f}",
                        ha="center",
                        va="center",
                        color=txt_color,
                        fontsize=9,
                        fontweight="bold",
                    )

        ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xticks(range(env.cols))
        ax.set_yticks(range(env.rows))
        ax.set_xlabel("Column")
        ax.set_ylabel("Row")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="State Value V*(s)")

    fig.suptitle(
        "MDP Value Iteration: Value Function & Optimal Policy Arrows",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_rl_learning_curves(
    ql_res: RLResult,
    sarsa_res: RLResult,
    output_path: Path,
    window: int = 50,
) -> None:
    """Save Q-Learning vs SARSA training reward curves with moving average."""
    fig, ax = plt.subplots(figsize=(10, 5.2))
    episodes = np.arange(1, len(ql_res.episode_rewards) + 1)

    for res, color in ((ql_res, "#2563EB"), (sarsa_res, "#EA580C")):
        rewards = pd.Series(res.episode_rewards)
        ma = rewards.rolling(window=window, min_periods=1).mean()
        ax.plot(episodes, rewards, color=color, alpha=0.15, linewidth=0.8)
        ax.plot(
            episodes,
            ma,
            color=color,
            linewidth=2.2,
            label=f"{res.algorithm} ({window}-ep Moving Avg)",
        )

    ax.set_title(
        f"RL Training Learning Curves (Stochastic Mode, p_slip = {DEFAULT_STOCHASTIC_SLIP:.2f})",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xlabel("Training Episode")
    ax.set_ylabel("Total Episode Reward")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_stochastic_benchmark_summary(
    stochastic_df: pd.DataFrame, output_path: Path
) -> None:
    """Save multi-metric bar chart comparing all approaches in Stochastic mode."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    algos = stochastic_df["Algorithm"].tolist()
    palette = ["#64748B", "#475569", "#334155", "#0F766E", "#D97706", "#B45309", "#2563EB", "#EA580C"]
    colors = palette[: len(algos)]

    axes[0].bar(algos, stochastic_df["Success Rate"] * 100.0, color=colors)
    axes[0].set_title("Success Rate (%)", fontweight="bold")
    axes[0].set_ylim(0, 110)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].bar(
        algos,
        stochastic_df["Avg Reward"],
        yerr=stochastic_df["Reward Std"],
        capsize=4,
        color=colors,
    )
    axes[1].set_title("Average Reward (± 1 SD)", fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    axes[2].bar(algos, stochastic_df["Avg Hazard Entries"], color=colors)
    axes[2].set_title("Avg Hazard Entries / Episode", fontweight="bold")
    axes[2].grid(axis="y", linestyle="--", alpha=0.4)

    for ax in axes:
        ax.tick_params(axis="x", rotation=32)

    fig.suptitle(
        f"Stochastic Benchmark Comparison ({DEFAULT_NUM_ROLLOUTS} Rollouts, p_slip = {DEFAULT_STOCHASTIC_SLIP:.2f})",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_rl_multiseed_robustness(
    p_slip: float = DEFAULT_STOCHASTIC_SLIP,
    num_rollouts: int = DEFAULT_NUM_ROLLOUTS,
    episodes: int = 2000,
    seeds: Tuple[int, ...] = RL_ROBUSTNESS_SEEDS,
) -> pd.DataFrame:
    """Evaluate Q-Learning and SARSA across multiple fixed training seeds."""
    rows: List[Dict[str, object]] = []
    eval_env = DeliveryEnv(EnvConfig(p_slip=p_slip, seed=42))

    for algo_name, train_fn in (("Q-Learning", q_learning), ("SARSA", sarsa)):
        seed_rewards: List[float] = []
        seed_success: List[float] = []
        seed_hazards: List[float] = []
        seed_times: List[float] = []

        for seed in seeds:
            cfg = RLConfig(alpha=0.10, gamma=MDP_GAMMA, episodes=episodes, seed=seed)
            train_env = DeliveryEnv(EnvConfig(p_slip=p_slip, seed=seed))
            res = train_fn(train_env, cfg)
            recs, _ = evaluate_policy(
                eval_env, res.policy, "Stochastic", algo_name, num_rollouts=num_rollouts
            )
            df = pd.DataFrame([r.__dict__ for r in recs])
            seed_rewards.append(float(df["total_reward"].mean()))
            seed_success.append(float(df["success"].mean()))
            seed_hazards.append(float(df["hazard_entries"].mean()))
            seed_times.append(res.training_time * 1000.0)

        rows.append(
            {
                "Algorithm": algo_name,
                "Training Seeds": str(list(seeds)),
                "Mean Success Rate": round(float(np.mean(seed_success)), 4),
                "Mean Reward": round(float(np.mean(seed_rewards)), 2),
                "Reward Std Across Seeds": round(float(np.std(seed_rewards, ddof=0)), 2),
                "Mean Hazard Entries": round(float(np.mean(seed_hazards)), 3),
                "Mean Training Time (ms)": round(float(np.mean(seed_times)), 1),
            }
        )

    return pd.DataFrame(rows)


def run_benchmark(
    num_rollouts: int = DEFAULT_NUM_ROLLOUTS,
    p_slip: float = DEFAULT_STOCHASTIC_SLIP,
    rl_episodes: int = 2000,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run full deterministic, stochastic, and multi-seed RL benchmarks."""
    for directory in (RAW_DIR, TABLES_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)

    det_env = DeliveryEnv(EnvConfig(p_slip=0.0, seed=42))
    sto_env = DeliveryEnv(EnvConfig(p_slip=p_slip, seed=42))
    rl_cfg = RLConfig(alpha=0.10, gamma=MDP_GAMMA, episodes=rl_episodes, seed=42)

    # --- 1. Classical Search (plans once on deterministic map) ---
    search_results: Dict[str, SearchResult] = {
        "BFS": bfs(det_env),
        "UCS": ucs(det_env),
        "A* (Manhattan)": astar(det_env, manhattan_distance, "A* (Manhattan)"),
        "A* (Euclidean)": astar(det_env, euclidean_distance, "A* (Euclidean)"),
    }

    # --- 2. MDP Planning (Value Iteration & Policy Iteration) ---
    det_vi = value_iteration(det_env, gamma=MDP_GAMMA, theta=MDP_THETA)
    det_pi = policy_iteration(det_env, gamma=MDP_GAMMA, theta=MDP_THETA)
    sto_vi = value_iteration(sto_env, gamma=MDP_GAMMA, theta=MDP_THETA)
    sto_pi = policy_iteration(sto_env, gamma=MDP_GAMMA, theta=MDP_THETA)

    # --- 3. Reinforcement Learning (baseline seed=42) ---
    det_ql = q_learning(DeliveryEnv(EnvConfig(p_slip=0.0, seed=42)), rl_cfg)
    det_sarsa = sarsa(DeliveryEnv(EnvConfig(p_slip=0.0, seed=42)), rl_cfg)

    sto_ql = q_learning(DeliveryEnv(EnvConfig(p_slip=p_slip, seed=42)), rl_cfg)
    sto_sarsa = sarsa(DeliveryEnv(EnvConfig(p_slip=p_slip, seed=42)), rl_cfg)

    # --- 4. Evaluate Deterministic Scenario ---
    det_raw: List[RolloutRecord] = []
    det_summary: List[Dict[str, object]] = []

    for name, s_res in search_results.items():
        recs, ev_t = evaluate_open_loop_actions(
            det_env, s_res.actions, "Deterministic", name, num_rollouts=1
        )
        det_raw.extend(recs)
        det_summary.append(
            _summarize_records(
                recs,
                eval_time_sec=ev_t,
                planning_time_sec=s_res.execution_time,
                expanded_nodes=s_res.expanded_nodes,
            )
        )

    for mdp_res in (det_vi, det_pi):
        recs, ev_t = evaluate_policy(
            det_env, mdp_res.policy, "Deterministic", mdp_res.algorithm, num_rollouts=1
        )
        det_raw.extend(recs)
        det_summary.append(
            _summarize_records(
                recs,
                eval_time_sec=ev_t,
                planning_time_sec=mdp_res.planning_time,
                mdp_iterations=mdp_res.iterations,
                mdp_state_updates=mdp_res.state_updates,
            )
        )

    for rl_res in (det_ql, det_sarsa):
        recs, ev_t = evaluate_policy(
            det_env, rl_res.policy, "Deterministic", rl_res.algorithm, num_rollouts=1
        )
        det_raw.extend(recs)
        det_summary.append(
            _summarize_records(
                recs,
                eval_time_sec=ev_t,
                training_time_sec=rl_res.training_time,
                rl_episodes=rl_res.config.episodes,
            )
        )

    # --- 5. Evaluate Stochastic Scenario ---
    sto_raw: List[RolloutRecord] = []
    sto_summary: List[Dict[str, object]] = []

    for name, s_res in search_results.items():
        recs, ev_t = evaluate_open_loop_actions(
            sto_env, s_res.actions, "Stochastic", name, num_rollouts=num_rollouts
        )
        sto_raw.extend(recs)
        sto_summary.append(
            _summarize_records(
                recs,
                eval_time_sec=ev_t,
                planning_time_sec=s_res.execution_time,
                expanded_nodes=s_res.expanded_nodes,
            )
        )

    for mdp_res in (sto_vi, sto_pi):
        recs, ev_t = evaluate_policy(
            sto_env, mdp_res.policy, "Stochastic", mdp_res.algorithm, num_rollouts=num_rollouts
        )
        sto_raw.extend(recs)
        sto_summary.append(
            _summarize_records(
                recs,
                eval_time_sec=ev_t,
                planning_time_sec=mdp_res.planning_time,
                mdp_iterations=mdp_res.iterations,
                mdp_state_updates=mdp_res.state_updates,
            )
        )

    for rl_res in (sto_ql, sto_sarsa):
        recs, ev_t = evaluate_policy(
            sto_env, rl_res.policy, "Stochastic", rl_res.algorithm, num_rollouts=num_rollouts
        )
        sto_raw.extend(recs)
        sto_summary.append(
            _summarize_records(
                recs,
                eval_time_sec=ev_t,
                training_time_sec=rl_res.training_time,
                rl_episodes=rl_res.config.episodes,
            )
        )

    # --- 6. Multi-Seed RL Robustness Check ---
    multiseed_df = run_rl_multiseed_robustness(
        p_slip=p_slip, num_rollouts=num_rollouts, episodes=rl_episodes
    )

    # --- 7. Save Raw Data & Summary Tables ---
    pd.DataFrame([r.__dict__ for r in det_raw]).to_csv(
        RAW_DIR / "deterministic_rollouts.csv", index=False
    )
    pd.DataFrame([r.__dict__ for r in sto_raw]).to_csv(
        RAW_DIR / "stochastic_rollouts.csv", index=False
    )

    rl_logs_df = pd.DataFrame(
        {
            "episode": np.arange(1, rl_episodes + 1),
            "q_learning_reward": sto_ql.episode_rewards,
            "q_learning_steps": sto_ql.episode_steps,
            "q_learning_success": sto_ql.episode_success,
            "q_learning_hazards": sto_ql.episode_hazard_entries,
            "sarsa_reward": sto_sarsa.episode_rewards,
            "sarsa_steps": sto_sarsa.episode_steps,
            "sarsa_success": sto_sarsa.episode_success,
            "sarsa_hazards": sto_sarsa.episode_hazard_entries,
            "epsilon": sto_ql.episode_epsilons,
        }
    )
    rl_logs_df.to_csv(RAW_DIR / "rl_training_logs.csv", index=False)

    det_df = pd.DataFrame(det_summary)
    sto_df = pd.DataFrame(sto_summary)
    det_df.to_csv(TABLES_DIR / "deterministic_summary.csv", index=False)
    sto_df.to_csv(TABLES_DIR / "stochastic_summary.csv", index=False)
    multiseed_df.to_csv(TABLES_DIR / "rl_multiseed_robustness.csv", index=False)

    # --- 8. Generate Figures ---
    mdp_det_path = trace_deterministic_policy_path(det_env, det_vi.policy)
    plot_path_visualization(
        det_env, search_results, mdp_det_path, FIGURES_DIR / "path_visualization.png"
    )
    plot_value_function_heatmaps(
        det_env, det_vi, sto_vi, FIGURES_DIR / "value_function_heatmap.png"
    )
    plot_rl_learning_curves(sto_ql, sto_sarsa, FIGURES_DIR / "rl_learning_curve.png")
    plot_stochastic_benchmark_summary(
        sto_df, FIGURES_DIR / "stochastic_benchmark_comparison.png"
    )

    print("\n=== Deterministic Summary ===")
    print(det_df.to_string(index=False))

    print(f"\n=== Stochastic Summary ({num_rollouts} rollouts, p_slip={p_slip}) ===")
    print(sto_df.to_string(index=False))

    print("\n=== Multi-Seed RL Robustness (5 Training Seeds) ===")
    print(multiseed_df.to_string(index=False))
    print(f"\nSaved tables to {TABLES_DIR} and figures to {FIGURES_DIR}.")

    return det_df, sto_df, multiseed_df


if __name__ == "__main__":
    run_benchmark()