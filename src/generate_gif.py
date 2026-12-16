"""Generate a dark-theme side-by-side animated GIF comparing Open-Loop A*
versus Closed-Loop MDP Value Iteration under stochastic dynamics (p_slip=0.20).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from src.environment import CellType, DeliveryEnv, EnvConfig, State
from src.mdp import value_iteration
from src.search import astar

OUTPUT_PATH = Path("results/figures/agent_simulation.gif")


def _record_open_loop(
    env: DeliveryEnv, actions: list, seed: int
) -> List[Tuple[State, float, str]]:
    state = env.reset(seed=seed)
    frames: List[Tuple[State, float, str]] = [(state, 0.0, "Running")]
    total_reward = 0.0

    for action in actions:
        state, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        if terminated:
            frames.append((state, total_reward, "GOAL REACHED"))
            return frames
        if truncated:
            frames.append((state, total_reward, "TRUNCATED"))
            return frames
        frames.append((state, total_reward, "Running"))

    frames.append((state, total_reward, "FAILED (Off-Course)"))
    return frames


def _record_closed_loop(
    env: DeliveryEnv, policy: dict, seed: int
) -> List[Tuple[State, float, str]]:
    state = env.reset(seed=seed)
    frames: List[Tuple[State, float, str]] = [(state, 0.0, "Running")]
    total_reward = 0.0

    for _ in range(env.config.max_steps):
        action = policy[state]
        state, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        if terminated:
            frames.append((state, total_reward, "GOAL REACHED"))
            break
        if truncated:
            frames.append((state, total_reward, "TRUNCATED"))
            break
        frames.append((state, total_reward, "Running"))

    return frames


def generate_simulation_gif(p_slip: float = 0.20) -> None:
    """Create and save the side-by-side animated simulation GIF."""
    det_env = DeliveryEnv(EnvConfig(p_slip=0.0, seed=42))
    sto_env = DeliveryEnv(EnvConfig(p_slip=p_slip, seed=42))

    astar_res = astar(det_env)
    mdp_res = value_iteration(sto_env, gamma=0.90, theta=1e-4)

    # Pick a reproducible seed from the benchmark range (1000-1199) where
    # open-loop A* slips off course while closed-loop MDP recovers and reaches Goal.
    chosen_seed = 1000
    a_frames: List[Tuple[State, float, str]] = []
    m_frames: List[Tuple[State, float, str]] = []
    for seed in range(1000, 1200):
        af = _record_open_loop(sto_env, astar_res.actions, seed)
        mf = _record_closed_loop(sto_env, mdp_res.policy, seed)
        if af[-1][2].startswith("FAILED") and mf[-1][2] == "GOAL REACHED" and len(mf) <= 16:
            chosen_seed = seed
            a_frames, m_frames = af, mf
            break

    max_len = max(len(a_frames), len(m_frames)) + 4  # pause 4 frames at end

    bg_color = "#0D1117"
    cell_colors = {
        CellType.NORMAL: "#161B22",
        CellType.TRAFFIC: "#422006",
        CellType.HAZARD: "#450A0A",
        CellType.OBSTACLE: "#30363D",
        CellType.START: "#1E3A5F",
        CellType.GOAL: "#064E3B",
    }
    labels = {
        CellType.START: ("S", "#93C5FD"),
        CellType.GOAL: ("G", "#6EE7B7"),
        CellType.TRAFFIC: ("T", "#FDE047"),
        CellType.HAZARD: ("!", "#FCA5A5"),
        CellType.OBSTACLE: ("#", "#6E7681"),
        CellType.NORMAL: ("", "#8B949E"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5.4), facecolor=bg_color)
    fig.subplots_adjust(top=0.80, bottom=0.12, left=0.05, right=0.95, wspace=0.18)

    def _draw_panel(
        ax: plt.Axes,
        title: str,
        frames: List[Tuple[State, float, str]],
        frame_idx: int,
        trail_color: str,
        agent_color: str,
    ) -> None:
        ax.clear()
        ax.set_facecolor(bg_color)
        idx = min(frame_idx, len(frames) - 1)
        cur_state, cur_reward, status = frames[idx]
        trail = [f[0] for f in frames[: idx + 1]]

        for r in range(sto_env.rows):
            for c in range(sto_env.cols):
                ctype = sto_env.cell_type((r, c))
                rect = patches.FancyBboxPatch(
                    (c + 0.05, r + 0.05),
                    0.90,
                    0.90,
                    boxstyle="round,pad=0.02,rounding_size=0.12",
                    facecolor=cell_colors[ctype],
                    edgecolor="#30363D",
                    linewidth=1.4,
                )
                ax.add_patch(rect)
                sym, sym_color = labels[ctype]
                if sym:
                    ax.text(
                        c + 0.5,
                        r + 0.5,
                        sym,
                        ha="center",
                        va="center",
                        fontsize=14,
                        fontweight="bold",
                        color=sym_color,
                        alpha=0.85,
                    )

        # Draw path trail
        if len(trail) > 1:
            xs = [c + 0.5 for _, c in trail]
            ys = [r + 0.5 for r, _ in trail]
            ax.plot(xs, ys, color=trail_color, linewidth=3.2, alpha=0.75, zorder=3)

        # Draw delivery robot marker
        ar, ac = cur_state
        glow = patches.Circle((ac + 0.5, ar + 0.5), 0.30, color=agent_color, alpha=0.25, zorder=4)
        bot = patches.Circle((ac + 0.5, ar + 0.5), 0.19, facecolor=agent_color, edgecolor="white", linewidth=1.8, zorder=5)
        ax.add_patch(glow)
        ax.add_patch(bot)

        status_color = "#34D399" if "GOAL" in status else ("#F87171" if "FAILED" in status else "#93C5FD")
        ax.set_title(
            f"{title}\nStep {idx}  |  Reward: {cur_reward:+.0f}  |  {status}",
            color=status_color,
            fontsize=11,
            fontweight="bold",
            pad=10,
        )
        ax.set_xlim(0, sto_env.cols)
        ax.set_ylim(sto_env.rows, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_aspect("equal")

    def update(frame_idx: int) -> None:
        _draw_panel(
            axes[0],
            "A* Search (Open-Loop)",
            a_frames,
            frame_idx,
            trail_color="#F87171",
            agent_color="#EF4444",
        )
        _draw_panel(
            axes[1],
            "MDP Value Iteration (Closed-Loop)",
            m_frames,
            frame_idx,
            trail_color="#34D399",
            agent_color="#10B981",
        )

    fig.suptitle(
        f"Live Stochastic Simulation (p_slip = {p_slip:.2f}, Seed = {chosen_seed})",
        color="#F0F6FC",
        fontsize=14,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5,
        0.04,
        "S = Warehouse   |   G = Customer (+100)   |   T = Traffic (-5)   |   ! = Hazard (-20)   |   # = Obstacle",
        ha="center",
        color="#8B949E",
        fontsize=9.5,
    )

    anim = animation.FuncAnimation(fig, update, frames=max_len, interval=450)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    anim.save(OUTPUT_PATH, writer=animation.PillowWriter(fps=2.2), dpi=130)
    plt.close(fig)
    print(f"Saved animated simulation GIF to {OUTPUT_PATH} (seed={chosen_seed})")


if __name__ == "__main__":
    generate_simulation_gif()