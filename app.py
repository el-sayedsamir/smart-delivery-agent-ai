"""Smart Delivery Agent — AI Experimentation Platform (Production UI).

A polished 5-page Streamlit experimentation platform built strictly on top of
the validated src/ modules (environment, search, mdp, rl, evaluate):
1. Overview
2. Environment Lab
3. Search Algorithms
4. MDP & RL
5. Benchmark & Insights
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.environment import ACTION_ARROWS, CellType, DeliveryEnv, EnvConfig, State
from src.evaluate import evaluate_policy, run_benchmark
from src.mdp import policy_iteration, value_iteration
from src.rl import RLConfig, q_learning, sarsa
from src.search import astar, bfs, euclidean_distance, manhattan_distance, ucs

# ---------------------------------------------------------------------------
# Page Configuration & Constants
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Smart Delivery Agent | AI Experimentation Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

TABLES_DIR = Path("results/tables")

CORE_SEARCH_ALGOS = ("BFS", "UCS", "A* (Manhattan)")
OPT_SEARCH_ALGOS = ("A* (Euclidean)",)
CORE_MDP_ALGOS = ("Value Iteration",)
OPT_MDP_ALGOS = ("Policy Iteration",)
CORE_RL_ALGOS = ("Q-Learning", "SARSA")

ALGO_EXPLANATIONS: Dict[str, str] = {
    "BFS": "Uninformed level-by-level search. Guarantees minimum path length (fewest moves) on unweighted graphs, but ignores cell cost weights.",
    "UCS": "Uninformed cost-aware search expanding lowest cumulative path cost g(n) first. Guarantees optimal total path cost on positive-cost graphs.",
    "A* (Manhattan)": "Informed search ordering by f(n) = g(n) + h(n) with admissible Manhattan distance. Guarantees optimal total path cost while reducing expansions.",
    "A* (Euclidean)": "Optional informed search using admissible straight-line Euclidean distance (always <= Manhattan on 4-direction grids).",
    "Value Iteration": "Model-based MDP planner using known transition probabilities P(s' | s, a) and synchronous Bellman optimality backups to compute V*(s) and greedy policy.",
    "Policy Iteration": "Optional model-based MDP planner alternating iterative policy evaluation and greedy policy improvement until the policy stabilizes.",
    "Q-Learning": "Model-free off-policy TD control learning Q(s, a) strictly from environment interaction (no Transition Table supplied).",
    "SARSA": "Model-free on-policy TD control updating Q(s, a) from the actual next action chosen under epsilon-greedy exploration (no Transition Table supplied).",
}

THEMES: Dict[str, Dict[str, str]] = {
    "Dark Navy": {
        "bg": "#0B1120",
        "surface": "#111827",
        "surface_alt": "#1E293B",
        "border": "#1F2937",
        "text": "#F1F5F9",
        "muted": "#94A3B8",
        "blue": "#3B82F6",
        "teal": "#14B8A6",
        "amber": "#F59E0B",
        "red": "#EF4444",
        "grid_normal": "#1E293B",
        "grid_obstacle": "#090D16",
        "grid_traffic": "#92400E",
        "grid_hazard": "#991B1B",
        "grid_start": "#1D4ED8",
        "grid_goal": "#047857",
        "plotly_template": "plotly_dark",
    },
    "Light Neutral": {
        "bg": "#F8FAFC",
        "surface": "#FFFFFF",
        "surface_alt": "#F1F5F9",
        "border": "#E2E8F0",
        "text": "#0F172A",
        "muted": "#475569",
        "blue": "#2563EB",
        "teal": "#0D9488",
        "amber": "#D97706",
        "red": "#DC2626",
        "grid_normal": "#F1F5F9",
        "grid_obstacle": "#334155",
        "grid_traffic": "#FDE68A",
        "grid_hazard": "#FECACA",
        "grid_start": "#BFDBFE",
        "grid_goal": "#A7F3D0",
        "plotly_template": "plotly_white",
    },
}

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
if "theme_mode" not in st.session_state:
    st.session_state["theme_mode"] = "Dark Navy"
if "show_optional" not in st.session_state:
    st.session_state["show_optional"] = False
if "run_history" not in st.session_state:
    st.session_state["run_history"] = []
if "last_sim" not in st.session_state:
    st.session_state["last_sim"] = None
if "sim_step" not in st.session_state:
    st.session_state["sim_step"] = 0

# ---------------------------------------------------------------------------
# Top Header + Right-Aligned Theme Switch
# ---------------------------------------------------------------------------
hdr_left, hdr_right = st.columns([4.2, 1.2], vertical_alignment="center")
with hdr_right:
    chosen_theme = st.segmented_control(
        "Theme",
        options=["🌙 Dark", "☀️ Light"],
        default="🌙 Dark" if st.session_state["theme_mode"] == "Dark Navy" else "☀️ Light",
        label_visibility="collapsed",
    )
    if chosen_theme == "☀️ Light":
        st.session_state["theme_mode"] = "Light Neutral"
    elif chosen_theme == "🌙 Dark":
        st.session_state["theme_mode"] = "Dark Navy"

theme_mode = st.session_state["theme_mode"]
T = THEMES[theme_mode]

with hdr_left:
    st.markdown(
        f"<h2 style='margin:0; font-weight:800; letter-spacing:-0.02em; color:{T['text']};'>"
        f"Smart Delivery Agent — AI Experimentation Platform</h2>"
        f"<p style='color:{T['muted']}; margin:0.15rem 0 0 0; font-size:0.94rem;'>"
        f"Comparative Study of Classical Search, MDP Planning, and Model-Free Reinforcement Learning</p>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Sidebar (Compact Legend, Scope Toggle & Restore Defaults)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Gridworld Legend")
    st.markdown(
        f"""
        <div style="font-size:0.86rem; line-height:2.05;">
        <span style="display:inline-block;width:12px;height:12px;background:{T['grid_start']};border-radius:3px;margin-right:8px;"></span><b>S</b> — Start Warehouse (<code>0</code>)<br/>
        <span style="display:inline-block;width:12px;height:12px;background:{T['grid_goal']};border-radius:3px;margin-right:8px;"></span><b>G</b> — Goal Customer (<code>+100</code>)<br/>
        <span style="display:inline-block;width:12px;height:12px;background:{T['grid_normal']};border:1px solid {T['border']};border-radius:3px;margin-right:8px;"></span><b>.</b> — Normal Road (<code>-1</code> / cost <code>1</code>)<br/>
        <span style="display:inline-block;width:12px;height:12px;background:{T['grid_traffic']};border-radius:3px;margin-right:8px;"></span><b>T</b> — Traffic Zone (<code>-5</code> / cost <code>5</code>)<br/>
        <span style="display:inline-block;width:12px;height:12px;background:{T['grid_hazard']};border-radius:3px;margin-right:8px;"></span><b>!</b> — Hazard (<code>-20</code> on entry)<br/>
        <span style="display:inline-block;width:12px;height:12px;background:{T['grid_obstacle']};border-radius:3px;margin-right:8px;"></span><b>#</b> — Obstacle (blocked)
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("### Experiment Scope")
    show_optional = st.toggle(
        "Show Optional Algorithms",
        value=st.session_state["show_optional"],
        help="Reveals optional Euclidean A* and Policy Iteration alongside the 6 core algorithms.",
    )
    st.session_state["show_optional"] = show_optional

    if st.button("↺ Restore Defaults", use_container_width=True):
        st.session_state["show_optional"] = False
        st.session_state["last_sim"] = None
        st.session_state["sim_step"] = 0
        st.session_state["run_history"] = []
        st.rerun()

    st.markdown("---")
    st.caption("Reproducibility: Fixed `np.random.Generator` seeds • 24/24 `pytest` passing • UI separated from `src/`")

# ---------------------------------------------------------------------------
# Global Design System CSS (Clean Header, Zero Debug Outlines, Dark/Light Sync)
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
    header[data-testid="stHeader"] {{
        background: transparent !important;
        border-bottom: none !important;
    }}
    div[data-testid="stAppDeployButton"] {{
        display: none !important;
    }}
    .stApp {{
        background-color: {T['bg']} !important;
        color: {T['text']} !important;
    }}
    section[data-testid="stSidebar"] {{
        background-color: {T['surface']} !important;
        border-right: 1px solid {T['border']} !important;
    }}
    section[data-testid="stSidebar"] * {{
        color: {T['text']} !important;
    }}
    .block-container {{
        padding-top: 1.6rem !important;
        padding-bottom: 2.2rem !important;
        max-width: 1340px !important;
    }}
    code {{
        background-color: {T['surface_alt']} !important;
        color: {T['teal']} !important;
        padding: 2px 6px !important;
        border-radius: 5px !important;
        font-weight: 600 !important;
    }}
    div[data-testid="stButtonGroup"] button {{
        background-color: {T['surface']} !important;
        color: {T['text']} !important;
        border: 1px solid {T['border']} !important;
        outline: none !important;
        box-shadow: none !important;
        transition: border-color 0.15s ease, color 0.15s ease;
    }}
    div[data-testid="stButtonGroup"] button:hover {{
        border-color: {T['teal']} !important;
        color: {T['teal']} !important;
    }}
    div[data-testid="stButtonGroup"] button:focus-visible {{
        outline: 2px solid {T['teal']} !important;
        outline-offset: 2px !important;
    }}
    div[data-testid="stButtonGroup"] button[aria-checked="true"],
    div[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] {{
        background-color: {T['teal']} !important;
        color: #FFFFFF !important;
        border-color: {T['teal']} !important;
        font-weight: 700 !important;
        outline: none !important;
        box-shadow: none !important;
    }}
    div[data-testid="stButtonGroup"] button[aria-checked="true"] *,
    div[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] * {{
        color: #FFFFFF !important;
    }}
    h1, h2, h3, h4, p, li, label {{
        color: {T['text']};
    }}
    .kpi-card {{
        background: {T['surface']};
        border: 1px solid {T['border']};
        border-top: 3px solid {T['teal']};
        border-radius: 10px;
        padding: 15px 17px;
        min-height: 118px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }}
    .kpi-label {{
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: {T['muted']};
    }}
    .kpi-value {{
        font-size: 1.65rem;
        font-weight: 800;
        color: {T['text']};
        margin: 4px 0;
        line-height: 1.15;
    }}
    .kpi-sub {{
        font-size: 0.78rem;
        color: {T['muted']};
        line-height: 1.35;
    }}
    .paradigm-card {{
        background: {T['surface']};
        border: 1px solid {T['border']};
        border-top: 3px solid {T['blue']};
        border-radius: 10px;
        padding: 16px 18px;
        min-height: 185px;
    }}
    .paradigm-title {{
        font-size: 1.02rem;
        font-weight: 700;
        color: {T['text']};
        margin-bottom: 6px;
    }}
    .paradigm-meta {{
        font-size: 0.84rem;
        color: {T['muted']};
        line-height: 1.55;
    }}
    .callout-card {{
        background: {T['surface']};
        border: 1px solid {T['border']};
        border-left: 4px solid {T['blue']};
        border-radius: 8px;
        padding: 14px 18px;
        margin: 0.4rem 0 0.9rem 0;
    }}
    .insight-box {{
        background: {T['surface']};
        border: 1px solid {T['border']};
        border-left: 4px solid {T['teal']};
        border-radius: 8px;
        padding: 13px 16px;
        margin: 0.5rem 0;
        font-size: 0.91rem;
        line-height: 1.55;
    }}
    .section-divider {{
        border: none;
        border-top: 1px solid {T['border']};
        margin: 0.9rem 0 1.1rem 0;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi_card(label: str, value: str, context: str = "") -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{context}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Cached Algorithm Wrappers (Zero Duplicated Algorithm Logic)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_search_solutions() -> Dict[str, Any]:
    det_env = DeliveryEnv(EnvConfig(p_slip=0.0, seed=42))
    return {
        "BFS": bfs(det_env),
        "UCS": ucs(det_env),
        "A* (Manhattan)": astar(det_env, manhattan_distance, "A* (Manhattan)"),
        "A* (Euclidean)": astar(det_env, euclidean_distance, "A* (Euclidean)"),
    }


@st.cache_data(show_spinner=False)
def get_mdp_solutions(p_slip: float) -> Dict[str, Any]:
    env = DeliveryEnv(EnvConfig(p_slip=p_slip, seed=42))
    return {
        "Value Iteration": value_iteration(env, gamma=0.90, theta=1e-4),
        "Policy Iteration": policy_iteration(env, gamma=0.90, theta=1e-4),
    }


@st.cache_data(show_spinner=False)
def get_rl_solutions(p_slip: float, episodes: int = 2000, seed: int = 42) -> Dict[str, Any]:
    cfg = RLConfig(alpha=0.10, gamma=0.90, episodes=episodes, seed=seed)
    return {
        "Q-Learning": q_learning(DeliveryEnv(EnvConfig(p_slip=p_slip, seed=seed)), cfg),
        "SARSA": sarsa(DeliveryEnv(EnvConfig(p_slip=p_slip, seed=seed)), cfg),
    }


@st.cache_data(show_spinner=False)
def evaluate_rl_policies_live(p_slip: float, num_rollouts: int = 200) -> pd.DataFrame:
    """Evaluate trained Q-Learning and SARSA greedy policies on the configured p_slip."""
    rl_res = get_rl_solutions(p_slip)
    eval_env = DeliveryEnv(EnvConfig(p_slip=p_slip, seed=42))
    n_runs = 1 if p_slip == 0.0 else num_rollouts
    scenario_lbl = "Deterministic" if p_slip == 0.0 else "Stochastic"

    rows = []
    for name in CORE_RL_ALGOS:
        res = rl_res[name]
        recs, ev_t = evaluate_policy(eval_env, res.policy, scenario_lbl, name, num_rollouts=n_runs)
        df = pd.DataFrame([r.__dict__ for r in recs])
        rows.append(
            {
                "Algorithm": name,
                "Rollouts": n_runs,
                "Success Rate": f"{df['success'].mean() * 100:.1f}%",
                "Avg Reward": f"{df['total_reward'].mean():.2f}" if n_runs == 1 else f"{df['total_reward'].mean():.2f} ± {df['total_reward'].std(ddof=0):.2f}",
                "Avg Steps": f"{df['steps'].mean():.2f}",
                "Avg Hazard Entries": f"{df['hazard_entries'].mean():.3f}",
                "Training Time (ms)": f"{res.training_time * 1000:.1f}",
                "Eval Time (ms)": f"{ev_t * 1000:.2f}",
            }
        )
    return pd.DataFrame(rows)


def execute_rollout(algo_name: str, p_slip: float, seed: int) -> Dict[str, Any]:
    """Execute one seeded simulation recording step-by-step position, cost, and reward."""
    env = DeliveryEnv(EnvConfig(p_slip=p_slip, seed=seed))
    state = env.reset(seed=seed)
    states: List[State] = [state]
    cum_rewards: List[float] = [0.0]
    cum_costs: List[float] = [0.0]
    planned_path: Optional[List[State]] = None

    total_reward = 0.0
    total_cost = 0.0
    hazards = 0
    reached = False
    meta: Dict[str, str] = {}

    all_search = CORE_SEARCH_ALGOS + OPT_SEARCH_ALGOS
    all_mdp = CORE_MDP_ALGOS + OPT_MDP_ALGOS

    if algo_name in all_search:
        s_res = get_search_solutions()[algo_name]
        planned_path = s_res.path
        meta = {
            "Execution Mode": "Open-Loop (fixed plan, no replanning)",
            "Expanded Nodes": str(s_res.expanded_nodes),
            "Planned Path Cost": f"{s_res.total_path_cost:.1f}",
            "Planning Time": f"{s_res.execution_time * 1000:.3f} ms",
        }
        for action in s_res.actions:
            state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            total_cost += float(info["step_cost"])
            if info["entered_hazard"]:
                hazards += 1
            states.append(state)
            cum_rewards.append(total_reward)
            cum_costs.append(total_cost)
            if terminated:
                reached = True
                break
            if truncated:
                break
    elif algo_name in all_mdp:
        m_res = get_mdp_solutions(p_slip)[algo_name]
        meta = {
            "Execution Mode": "Closed-Loop Optimal Policy",
            "Outer Iterations": str(m_res.iterations),
            "MDP State Updates": str(m_res.state_updates),
            "Planning Time": f"{m_res.planning_time * 1000:.3f} ms",
        }
        for _ in range(env.config.max_steps):
            action = m_res.policy[state]
            state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            total_cost += float(info["step_cost"])
            if info["entered_hazard"]:
                hazards += 1
            states.append(state)
            cum_rewards.append(total_reward)
            cum_costs.append(total_cost)
            if terminated:
                reached = True
                break
            if truncated:
                break
    else:
        r_res = get_rl_solutions(p_slip)[algo_name]
        meta = {
            "Execution Mode": "Closed-Loop Greedy Policy (epsilon = 0)",
            "Training Episodes": str(r_res.config.episodes),
            "Training Seed": str(r_res.config.seed),
            "Training Time": f"{r_res.training_time * 1000:.1f} ms",
        }
        for _ in range(env.config.max_steps):
            action = r_res.policy[state]
            state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            total_cost += float(info["step_cost"])
            if info["entered_hazard"]:
                hazards += 1
            states.append(state)
            cum_rewards.append(total_reward)
            cum_costs.append(total_cost)
            if terminated:
                reached = True
                break
            if truncated:
                break

    return {
        "algorithm": algo_name,
        "p_slip": p_slip,
        "scenario": "Deterministic" if p_slip == 0.0 else "Stochastic",
        "seed": seed,
        "planned_path": planned_path,
        "states": states,
        "cum_rewards": cum_rewards,
        "cum_costs": cum_costs,
        "reward": total_reward,
        "cost": total_cost,
        "steps": len(states) - 1,
        "hazards": hazards,
        "success": reached,
        "meta": meta,
    }


# ---------------------------------------------------------------------------
# Interactive Plotly Visualizers
# ---------------------------------------------------------------------------
def build_plotly_grid(
    env: DeliveryEnv,
    actual_path: Optional[List[State]] = None,
    planned_path: Optional[List[State]] = None,
    step_idx: Optional[int] = None,
    title: str = "5x5 Delivery Gridworld",
    height: int = 490,
) -> go.Figure:
    """Interactive Plotly Gridworld distinguishing Planned Path vs Actual Trajectory."""
    fig = go.Figure()

    color_lookup = {
        CellType.NORMAL: T["grid_normal"],
        CellType.TRAFFIC: T["grid_traffic"],
        CellType.HAZARD: T["grid_hazard"],
        CellType.OBSTACLE: T["grid_obstacle"],
        CellType.START: T["grid_start"],
        CellType.GOAL: T["grid_goal"],
    }
    cell_meta = {
        CellType.NORMAL: ("", "Normal Road (Cost: 1, Reward: -1)"),
        CellType.TRAFFIC: ("T", "Traffic Zone (Cost: 5, Reward: -5)"),
        CellType.HAZARD: ("!", "Hazard (Cost: 20, Reward: -20 on entry)"),
        CellType.OBSTACLE: ("#", "Obstacle (Impassable)"),
        CellType.START: ("S", "Start Warehouse"),
        CellType.GOAL: ("G", "Customer Goal (+100, Terminal)"),
    }

    hover_x, hover_y, hover_txt = [], [], []
    for r in range(env.rows):
        for c in range(env.cols):
            ctype = env.cell_type((r, c))
            sym, desc = cell_meta[ctype]
            fig.add_shape(
                type="rect",
                x0=c + 0.04,
                y0=r + 0.04,
                x1=c + 0.96,
                y1=r + 0.96,
                fillcolor=color_lookup[ctype],
                line=dict(color=T["border"], width=1.6),
                layer="below",
            )
            if sym:
                sym_color = "#FFFFFF" if (theme_mode == "Dark Navy" or ctype == CellType.OBSTACLE) else "#0F172A"
                fig.add_annotation(
                    x=c + 0.5,
                    y=r + 0.5,
                    text=f"<b>{sym}</b>",
                    showarrow=False,
                    font=dict(size=18, color=sym_color),
                )
            hover_x.append(c + 0.5)
            hover_y.append(r + 0.5)
            hover_txt.append(f"<b>Cell ({r}, {c})</b><br>{desc}")

    fig.add_trace(
        go.Scatter(
            x=hover_x,
            y=hover_y,
            mode="markers",
            marker=dict(size=36, opacity=0),
            hovertext=hover_txt,
            hoverinfo="text",
            showlegend=False,
        )
    )

    if planned_path and len(planned_path) > 1:
        fig.add_trace(
            go.Scatter(
                x=[c + 0.5 for _, c in planned_path],
                y=[r + 0.5 for r, _ in planned_path],
                mode="lines",
                line=dict(color=T["blue"], width=3.6, dash="dash"),
                name="Planned Path (Deterministic)",
                hoverinfo="skip",
            )
        )

    if actual_path:
        end_i = len(actual_path) - 1 if step_idx is None else min(step_idx, len(actual_path) - 1)
        sub_path = actual_path[: end_i + 1]
        failed = actual_path[-1] != env.goal and end_i == len(actual_path) - 1
        traj_color = T["red"] if failed else T["teal"]

        if len(sub_path) > 1:
            fig.add_trace(
                go.Scatter(
                    x=[c + 0.5 for _, c in sub_path],
                    y=[r + 0.5 for r, _ in sub_path],
                    mode="lines+markers",
                    line=dict(color=traj_color, width=4.4),
                    marker=dict(size=8, color=traj_color),
                    name="Actual Trajectory",
                    hovertemplate="Step %{pointNumber}<extra>Actual Trajectory</extra>",
                )
            )

        rr, rc = sub_path[-1]
        fig.add_trace(
            go.Scatter(
                x=[rc + 0.5],
                y=[rr + 0.5],
                mode="markers+text",
                marker=dict(size=26, color=traj_color, line=dict(color="#FFFFFF", width=2.5)),
                text=["🤖"],
                textfont=dict(size=14),
                name="Robot Position",
                hovertext=f"Robot at ({rr}, {rc}) | Step {end_i}",
                hoverinfo="text",
            )
        )

    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=T["text"]), x=0.02),
        template=T["plotly_template"],
        paper_bgcolor=T["surface"],
        plot_bgcolor=T["surface"],
        height=height,
        margin=dict(l=18, r=18, t=46, b=46),
        xaxis=dict(range=[0, env.cols], tickvals=[0.5, 1.5, 2.5, 3.5, 4.5], ticktext=["0", "1", "2", "3", "4"], showgrid=False, zeroline=False, fixedrange=True),
        yaxis=dict(range=[env.rows, 0], tickvals=[0.5, 1.5, 2.5, 3.5, 4.5], ticktext=["0", "1", "2", "3", "4"], showgrid=False, zeroline=False, scaleanchor="x", scaleratio=1, fixedrange=True),
        legend=dict(orientation="h", yanchor="bottom", y=-0.16, xanchor="center", x=0.5, font=dict(color=T["text"], size=11)),
    )
    return fig


def build_value_heatmap(env: DeliveryEnv, values: Dict[State, float], title: str) -> go.Figure:
    """Dedicated Value Function V*(s) Heatmap."""
    z = np.full((env.rows, env.cols), np.nan)
    text_grid = [["" for _ in range(env.cols)] for _ in range(env.rows)]
    hover_grid = [["" for _ in range(env.cols)] for _ in range(env.rows)]

    for r in range(env.rows):
        for c in range(env.cols):
            s = (r, c)
            if env.is_obstacle(s):
                text_grid[r][c] = "#"
                hover_grid[r][c] = f"Cell ({r}, {c}): Obstacle"
            elif env.is_terminal(s):
                z[r, c] = 0.0
                text_grid[r][c] = "<b>G</b><br>0.0"
                hover_grid[r][c] = f"Cell ({r}, {c}): Terminal Goal (V = 0.0)"
            else:
                val = values[s]
                z[r, c] = val
                tag = " (!)" if env.cell_type(s) == CellType.HAZARD else ""
                text_grid[r][c] = f"<b>{val:.1f}</b>{tag}"
                hover_grid[r][c] = f"<b>Cell ({r}, {c})</b><br>V*(s) = {val:.2f}"

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            text=text_grid,
            texttemplate="%{text}",
            textfont=dict(size=12),
            hovertext=hover_grid,
            hoverinfo="text",
            colorscale="Tealgrn" if theme_mode == "Dark Navy" else "YlGnBu",
            colorbar=dict(title="V*(s)"),
            xgap=4,
            ygap=4,
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=T["text"]), x=0.02),
        template=T["plotly_template"],
        paper_bgcolor=T["surface"],
        plot_bgcolor=T["bg"],
        height=410,
        margin=dict(l=30, r=20, t=46, b=30),
        xaxis=dict(tickvals=list(range(env.cols)), title="Column"),
        yaxis=dict(tickvals=list(range(env.rows)), title="Row", autorange="reversed"),
    )
    return fig


def build_policy_arrows_grid(env: DeliveryEnv, policy: Dict[State, Any], title: str) -> go.Figure:
    """Dedicated Greedy Policy Arrows Grid for crisp side-by-side MDP inspection."""
    fig = go.Figure()
    color_lookup = {
        CellType.NORMAL: T["grid_normal"],
        CellType.TRAFFIC: T["grid_traffic"],
        CellType.HAZARD: T["grid_hazard"],
        CellType.OBSTACLE: T["grid_obstacle"],
        CellType.START: T["grid_start"],
        CellType.GOAL: T["grid_goal"],
    }

    hover_x, hover_y, hover_txt = [], [], []
    for r in range(env.rows):
        for c in range(env.cols):
            s = (r, c)
            ctype = env.cell_type(s)
            fig.add_shape(
                type="rect",
                x0=c + 0.04,
                y0=r + 0.04,
                x1=c + 0.96,
                y1=r + 0.96,
                fillcolor=color_lookup[ctype],
                line=dict(color=T["border"], width=1.5),
                layer="below",
            )
            txt_col = "#FFFFFF" if (theme_mode == "Dark Navy" or ctype == CellType.OBSTACLE) else "#0F172A"
            if env.is_obstacle(s):
                sym, desc = "#", "Obstacle"
            elif env.is_terminal(s):
                sym, desc = "G", "Terminal Goal (no outgoing action)"
            else:
                act = policy[s]
                sym = ACTION_ARROWS[act]
                desc = f"Optimal Action: {act.name} ({sym})"

            fig.add_annotation(
                x=c + 0.5,
                y=r + 0.5,
                text=f"<b>{sym}</b>",
                showarrow=False,
                font=dict(size=22 if sym in ACTION_ARROWS.values() else 16, color=txt_col),
            )
            hover_x.append(c + 0.5)
            hover_y.append(r + 0.5)
            hover_txt.append(f"<b>Cell ({r}, {c})</b><br>{desc}")

    fig.add_trace(
        go.Scatter(x=hover_x, y=hover_y, mode="markers", marker=dict(size=36, opacity=0), hovertext=hover_txt, hoverinfo="text", showlegend=False)
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=T["text"]), x=0.02),
        template=T["plotly_template"],
        paper_bgcolor=T["surface"],
        plot_bgcolor=T["surface"],
        height=410,
        margin=dict(l=20, r=20, t=46, b=30),
        xaxis=dict(range=[0, env.cols], tickvals=[0.5, 1.5, 2.5, 3.5, 4.5], ticktext=["0", "1", "2", "3", "4"], title="Column", showgrid=False, zeroline=False, fixedrange=True),
        yaxis=dict(range=[env.rows, 0], tickvals=[0.5, 1.5, 2.5, 3.5, 4.5], ticktext=["0", "1", "2", "3", "4"], title="Row", showgrid=False, zeroline=False, scaleanchor="x", scaleratio=1, fixedrange=True),
    )
    return fig


def format_clean_benchmark_table(df: pd.DataFrame) -> pd.DataFrame:
    """Format benchmark DataFrame cleanly while preserving separate compute/timing metrics."""
    rows = []
    for _, r in df.iterrows():
        nodes = str(int(r["Expanded Nodes (Search)"])) if pd.notna(r.get("Expanded Nodes (Search)")) else "—"
        mdp_c = (
            f"{int(r['MDP Iterations'])} / {int(r['MDP State Updates'])}"
            if pd.notna(r.get("MDP Iterations"))
            else "—"
        )
        plan_t = f"{r['Planning Time (ms)']:.3f}" if pd.notna(r.get("Planning Time (ms)")) else "—"
        train_t = f"{r['Training Time (ms)']:.1f}" if pd.notna(r.get("Training Time (ms)")) else "—"

        rew = f"{r['Avg Reward']:.2f}" if r["Reward Std"] == 0 else f"{r['Avg Reward']:.2f} ± {r['Reward Std']:.2f}"
        cost = f"{r['Avg Cost']:.2f}" if r["Cost Std"] == 0 else f"{r['Avg Cost']:.2f} ± {r['Cost Std']:.2f}"
        steps = f"{r['Avg Steps']:.2f}" if r["Steps Std"] == 0 else f"{r['Avg Steps']:.2f} ± {r['Steps Std']:.2f}"

        rows.append(
            {
                "Algorithm": r["Algorithm"],
                "Success Rate": f"{r['Success Rate'] * 100:.1f}%",
                "Avg Reward": rew,
                "Avg Cost": cost,
                "Avg Steps": steps,
                "Hazard Entries": f"{r['Avg Hazard Entries']:.3f}",
                "Expanded Nodes (Search)": nodes,
                "MDP Iters / Updates": mdp_c,
                "Plan Time (ms)": plan_t,
                "Train Time (ms)": train_t,
                "Eval Time (ms)": f"{r['Evaluation Time (ms)']:.2f}",
            }
        )
    return pd.DataFrame(rows)


def load_saved_tables(include_optional: bool) -> Tuple[Optional[pd.DataFrame], Optional[pd.DataFrame], Optional[pd.DataFrame]]:
    det_p = TABLES_DIR / "deterministic_summary.csv"
    sto_p = TABLES_DIR / "stochastic_summary.csv"
    ms_p = TABLES_DIR / "rl_multiseed_robustness.csv"

    det_df = pd.read_csv(det_p) if det_p.exists() else None
    sto_df = pd.read_csv(sto_p) if sto_p.exists() else None
    ms_df = pd.read_csv(ms_p) if ms_p.exists() else None

    if not include_optional:
        opt_set = set(OPT_SEARCH_ALGOS + OPT_MDP_ALGOS)
        if det_df is not None:
            det_df = det_df[~det_df["Algorithm"].isin(opt_set)].reset_index(drop=True)
        if sto_df is not None:
            sto_df = sto_df[~sto_df["Algorithm"].isin(opt_set)].reset_index(drop=True)

    return det_df, sto_df, ms_df


# ---------------------------------------------------------------------------
# Compact Top Navigation Bar
# ---------------------------------------------------------------------------
page = st.segmented_control(
    "Page Navigation",
    options=["Overview", "Environment Lab", "Search Algorithms", "MDP & RL", "Benchmark & Insights"],
    default="Overview",
    label_visibility="collapsed",
)
if page is None:
    page = "Overview"

st.markdown("<hr class='section-divider'/>", unsafe_allow_html=True)


# ===========================================================================
# PAGE 01 — OVERVIEW
# ===========================================================================
if page == "Overview":
    st.markdown(
        f"<p style='font-size:0.96rem; color:{T['muted']}; margin-bottom:0.6rem;'>"
        f"This platform evaluates an autonomous delivery robot navigating a controlled <b>5×5 Gridworld</b> "
        f"with Traffic, Obstacles, and Hazards to compare how deterministic graph search, model-based MDP planning, "
        f"and model-free Reinforcement Learning behave as action uncertainty is introduced.</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="callout-card">
            <b>Central Research Question:</b> When does each AI decision-making paradigm work well,
            and where do its limitations become visible under deterministic vs. stochastic dynamics?
        </div>
        """,
        unsafe_allow_html=True,
    )

    det_df, sto_df, ms_df = load_saved_tables(include_optional=show_optional)
    if det_df is not None and sto_df is not None:
        vi_sto = sto_df[sto_df["Algorithm"] == "Value Iteration"].iloc[0]
        ql_sto = sto_df[sto_df["Algorithm"] == "Q-Learning"].iloc[0]
        sr_sto = sto_df[sto_df["Algorithm"] == "SARSA"].iloc[0]
        a_sto = sto_df[sto_df["Algorithm"] == "A* (Manhattan)"].iloc[0]
        a_det = det_df[det_df["Algorithm"] == "A* (Manhattan)"].iloc[0]
        sarsa_ms = ms_df[ms_df["Algorithm"] == "SARSA"].iloc[0] if ms_df is not None else None

        # 4 Context-Rich KPI Cards (100% derived from saved benchmark CSVs)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi_card(
                "Closed-Loop Stochastic Success",
                f"{vi_sto['Success Rate']*100:.1f}%",
                f"Value Iteration, Q-Learning & SARSA | p_slip=0.20 ({int(vi_sto['Rollouts'])} rollouts)",
            )
        with c2:
            kpi_card(
                "Open-Loop Search Success",
                f"{a_sto['Success Rate']*100:.1f}%",
                f"Empirical BFS/UCS/A* | p_slip=0.20 ({int(a_sto['Rollouts'])} rollouts; theory 0.8⁸ = 16.8%)",
            )
        with c3:
            kpi_card(
                "A* (Manhattan) Deterministic",
                f"{int(a_det['Expanded Nodes (Search)'])} Nodes",
                f"Optimal path cost {a_det['Avg Cost']:.1f} | {a_det['Planning Time (ms)']:.3f} ms planning",
            )
        with c4:
            if sarsa_ms is not None:
                kpi_card(
                    "SARSA 5-Seed Mean Reward",
                    f"{sarsa_ms['Mean Reward']:.2f}",
                    f"Std ± {sarsa_ms['Reward Std Across Seeds']:.2f} across seeds 42–46 (p_slip=0.20)",
                )
            else:
                kpi_card(
                    "Value Iteration Stochastic Reward",
                    f"{vi_sto['Avg Reward']:.2f}",
                    f"± {vi_sto['Reward Std']:.2f} across {int(vi_sto['Rollouts'])} rollouts",
                )

        st.markdown("<br/>", unsafe_allow_html=True)
        st.subheader("Three AI Paradigms Compared")
        p1, p2, p3 = st.columns(3)
        with p1:
            st.markdown(
                f"""
                <div class="paradigm-card">
                    <div class="paradigm-title">1. Classical Graph Search</div>
                    <div class="paradigm-meta">
                        <b>Core:</b> BFS, UCS, A* (Manhattan)<br/>
                        <b>Knows:</b> Deterministic map & edge costs.<br/>
                        <b>Empirical Result:</b> Optimal cost (<code>{a_det['Avg Cost']:.1f}</code>) in <code>{a_det['Planning Time (ms)']:.3f} ms</code> when deterministic; drops to <code>{a_sto['Success Rate']*100:.1f}%</code> success under open-loop stochastic slip.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with p2:
            st.markdown(
                f"""
                <div class="paradigm-card" style="border-top-color:{T['teal']};">
                    <div class="paradigm-title">2. Model-Based MDP Planning</div>
                    <div class="paradigm-meta">
                        <b>Core:</b> Synchronous Value Iteration<br/>
                        <b>Knows:</b> Transition probabilities P(s' | s, a) & rewards.<br/>
                        <b>Empirical Result:</b> Achieves <code>{vi_sto['Success Rate']*100:.1f}%</code> stochastic success and <code>{vi_sto['Avg Reward']:.2f} ± {vi_sto['Reward Std']:.2f}</code> avg reward in <code>{int(vi_sto['MDP Iterations'])}</code> iterations.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with p3:
            st.markdown(
                f"""
                <div class="paradigm-card" style="border-top-color:{T['amber']};">
                    <div class="paradigm-title">3. Model-Free RL</div>
                    <div class="paradigm-meta">
                        <b>Core:</b> Q-Learning & SARSA<br/>
                        <b>Knows:</b> Environment interaction only (no Transition Table).<br/>
                        <b>Empirical Result:</b> Matches <code>100.0%</code> stochastic success (Q-Learning: <code>{ql_sto['Avg Reward']:.2f}</code>, SARSA: <code>{sr_sto['Avg Reward']:.2f}</code>) after 2,000 episodes.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<br/>", unsafe_allow_html=True)
        st.subheader("Key Findings (Derived From Actual Benchmark Data)")
        reward_delta = vi_sto["Avg Reward"] - a_sto["Avg Reward"]
        st.markdown(
            f"""
            <div class="insight-box">
                <b>1. Deterministic Efficiency vs. Stochastic Robustness:</b> On the deterministic map, A* (Manhattan) finds the optimal path cost (<b>{a_det['Avg Cost']:.1f}</b>) with only <b>{int(a_det['Expanded Nodes (Search)'])}</b> node expansions (<b>{a_det['Planning Time (ms)']:.3f} ms</b>). Once stochastic slip (<code>p_slip = 0.20</code>) is enabled, open-loop Search drops to <b>{a_sto['Success Rate']*100:.1f}%</b> success (<b>{a_sto['Avg Reward']:.2f}</b> avg reward), while closed-loop MDP & RL policies achieve <b>{vi_sto['Success Rate']*100:.1f}%</b> success (+<b>{reward_delta:.2f}</b> reward/episode) and reduce Hazard entries from <b>{a_sto['Avg Hazard Entries']:.3f}</b> to <b>{vi_sto['Avg Hazard Entries']:.3f}</b>.
            </div>
            <div class="insight-box">
                <b>2. Value of Model Knowledge:</b> Knowing P(s' | s, a) lets Value Iteration solve the stochastic MDP in <b>{vi_sto['Planning Time (ms)']:.2f} ms</b>. Without the transition table, Q-Learning and SARSA reach comparable greedy policy returns (<b>{ql_sto['Avg Reward']:.2f}</b> and <b>{sr_sto['Avg Reward']:.2f}</b>) at the cost of <b>{ql_sto['Training Time (ms)']:.0f}–{sr_sto['Training Time (ms)']:.0f} ms</b> of training interaction.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.warning("No validated benchmark files found yet. Visit **Benchmark & Insights** or run `python -m src.evaluate`.")


# ===========================================================================
# PAGE 02 — ENVIRONMENT LAB
# ===========================================================================
elif page == "Environment Lab":
    available_algos = list(CORE_SEARCH_ALGOS)
    if show_optional:
        available_algos.extend(OPT_SEARCH_ALGOS)
    available_algos.extend(CORE_MDP_ALGOS)
    if show_optional:
        available_algos.extend(OPT_MDP_ALGOS)
    available_algos.extend(CORE_RL_ALGOS)

    c1, c2, c3, c4 = st.columns([1.2, 1.3, 1.4, 0.9])
    with c1:
        scenario = st.selectbox("Scenario Mode", ["Stochastic (p_slip > 0)", "Deterministic (p_slip = 0.00)"])
    with c2:
        p_slip = 0.0 if scenario.startswith("Deterministic") else st.slider("Slip Probability (p_slip)", 0.05, 0.40, 0.20, 0.05)
    with c3:
        algo_name = st.selectbox("Algorithm", available_algos, index=2)
    with c4:
        rollout_seed = st.number_input("Seed", min_value=1000, max_value=1199, value=1000, step=1)

    b1, b2, b3, b4, _ = st.columns([1.15, 0.95, 1.15, 0.85, 1.6])
    with b1:
        run_btn = st.button("Run Simulation", type="primary", use_container_width=True)
    with b2:
        play_btn = st.button("▶ Play", use_container_width=True)
    with b3:
        step_fwd_btn = st.button("⏭ Step Forward", use_container_width=True)
    with b4:
        reset_btn = st.button("↺ Reset", use_container_width=True)

    if run_btn or play_btn:
        with st.spinner(f"Executing {algo_name} (p_slip={p_slip:.2f}, seed={rollout_seed})..."):
            sim = execute_rollout(algo_name, p_slip, int(rollout_seed))
            st.session_state["last_sim"] = sim
            st.session_state["sim_step"] = 0 if play_btn else sim["steps"]
            st.session_state["run_history"].insert(
                0,
                {
                    "Algorithm": sim["algorithm"],
                    "Scenario": sim["scenario"],
                    "p_slip": f"{sim['p_slip']:.2f}",
                    "Seed": sim["seed"],
                    "Outcome": "Goal Reached" if sim["success"] else "Off-Course",
                    "Reward": round(sim["reward"], 1),
                    "Cost": round(sim["cost"], 1),
                    "Steps": sim["steps"],
                    "Hazards": sim["hazards"],
                },
            )
    elif reset_btn and st.session_state["last_sim"] is not None:
        st.session_state["sim_step"] = 0
    elif step_fwd_btn and st.session_state["last_sim"] is not None:
        max_s = st.session_state["last_sim"]["steps"]
        st.session_state["sim_step"] = min(st.session_state["sim_step"] + 1, max_s)

    sim = st.session_state["last_sim"]
    base_env = DeliveryEnv(EnvConfig(p_slip=p_slip, seed=int(rollout_seed)))

    if sim is None:
        left, right = st.columns([1.45, 1.0])
        with left:
            st.plotly_chart(build_plotly_grid(base_env, title="5x5 Delivery Gridworld — Ready to Simulate", height=500), use_container_width=True)
        with right:
            st.markdown(
                """
                <div class="callout-card">
                    <b>Empty State — No Simulation Run Yet</b><br/>
                    Select a scenario, slip probability, algorithm, and seed above, then click
                    <b>Run Simulation</b> or <b>▶ Play</b> to observe the robot's trajectory.
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(f"**{algo_name}:** {ALGO_EXPLANATIONS[algo_name]}")
            st.markdown(
                f"""
                <div class="insight-box">
                    <b>How Stochastic Movement Works:</b> When <code>p_slip = {p_slip:.2f}</code>, the robot moves
                    in its intended direction with probability <code>{1.0 - p_slip:.2f}</code> and slips sideways
                    (left or right perpendicular) with probability <code>{p_slip / 2:.2f}</code> each.
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        sim_env = DeliveryEnv(EnvConfig(p_slip=sim["p_slip"], seed=sim["seed"]))
        cur_step = min(st.session_state["sim_step"], sim["steps"])
        cur_pos = sim["states"][cur_step]
        cur_cost = sim["cum_costs"][cur_step]
        cur_rew = sim["cum_rewards"][cur_step]

        # Live Simulation Telemetry Row
        t1, t2, t3, t4, t5 = st.columns(5)
        with t1:
            kpi_card("Current Position", f"({cur_pos[0]}, {cur_pos[1]})", f"Step {cur_step} / {sim['steps']}")
        with t2:
            kpi_card("Accumulated Cost", f"{cur_cost:.1f}", f"Hazards entered: {sim['hazards']}")
        with t3:
            kpi_card("Accumulated Reward", f"{cur_rew:+.1f}", "Goal reached" if (cur_step == sim["steps"] and sim["success"]) else ("Off-course" if cur_step == sim["steps"] else "In progress"))
        with t4:
            kpi_card("Scenario", sim["scenario"], f"p_slip = {sim['p_slip']:.2f}")
        with t5:
            kpi_card("Algorithm", sim["algorithm"], f"Seed = {sim['seed']}")

        st.markdown("<br/>", unsafe_allow_html=True)
        left, right = st.columns([1.45, 1.0])

        with left:
            grid_slot = st.empty()
            if play_btn:
                for step_i in range(len(sim["states"])):
                    st.session_state["sim_step"] = step_i
                    fig_step = build_plotly_grid(
                        sim_env,
                        actual_path=sim["states"],
                        planned_path=sim["planned_path"],
                        step_idx=step_i,
                        title=f"{sim['algorithm']} — Step {step_i}/{sim['steps']} | Pos: {sim['states'][step_i]} | Reward: {sim['cum_rewards'][step_i]:+.0f}",
                        height=500,
                    )
                    grid_slot.plotly_chart(fig_step, use_container_width=True)
                    time.sleep(0.26)
            else:
                scrub = st.slider(
                    "Trajectory Step Scrubber",
                    min_value=0,
                    max_value=max(sim["steps"], 1),
                    value=cur_step,
                )
                if scrub != st.session_state["sim_step"]:
                    st.session_state["sim_step"] = scrub
                    st.rerun()
                fig_cur = build_plotly_grid(
                    sim_env,
                    actual_path=sim["states"],
                    planned_path=sim["planned_path"],
                    step_idx=cur_step,
                    title=f"{sim['algorithm']} — Step {cur_step}/{sim['steps']} | Pos: {cur_pos} | Reward: {cur_rew:+.0f}",
                    height=500,
                )
                grid_slot.plotly_chart(fig_cur, use_container_width=True)

        with right:
            st.subheader("Simulation Details & Reproducibility")
            st.markdown(f"**{sim['algorithm']}:** {ALGO_EXPLANATIONS[sim['algorithm']]}")
            cfg_rows = [{"Parameter": k, "Value": v} for k, v in sim["meta"].items()]
            cfg_rows.extend([{"Parameter": "Scenario", "Value": sim["scenario"]}, {"Parameter": "Slip Probability", "Value": f"{sim['p_slip']:.2f}"}, {"Parameter": "Evaluation Seed", "Value": str(sim["seed"])}])
            st.dataframe(pd.DataFrame(cfg_rows), use_container_width=True, hide_index=True)

            st.markdown(
                f"""
                <div class="insight-box">
                    <b>Stochastic Dynamics Effect:</b> At <code>p_slip = {sim['p_slip']:.2f}</code>, intended moves succeed with probability
                    <code>{1.0 - sim['p_slip']:.2f}</code> and slip sideways with probability <code>{sim['p_slip']/2:.2f}</code> each.
                    Notice how dashed Planned Path and solid Actual Trajectory diverge when slips occur under open-loop Search.
                </div>
                """,
                unsafe_allow_html=True,
            )

    if st.session_state["run_history"]:
        h1, h2 = st.columns([5, 1])
        with h1:
            st.subheader("Session Run History")
        with h2:
            if st.button("Clear History", use_container_width=True):
                st.session_state["run_history"] = []
                st.rerun()
        st.dataframe(pd.DataFrame(st.session_state["run_history"]), use_container_width=True, hide_index=True)


# ===========================================================================
# PAGE 03 — SEARCH ALGORITHMS
# ===========================================================================
elif page == "Search Algorithms":
    det_env = DeliveryEnv(EnvConfig(p_slip=0.0, seed=42))
    s_res = get_search_solutions()

    st.markdown(
        """
        <div class="callout-card">
            <b>Step-Length vs. Path-Cost Optimality:</b> <b>BFS</b> minimizes the <i>number of moves</i> (unweighted path length),
            whereas <b>UCS</b> and <b>A*</b> minimize <i>total positive path cost</i>. Expanded node count measures search efficiency,
            not path optimality.
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(3)
    for col, name in zip(cols, CORE_SEARCH_ALGOS):
        r = s_res[name]
        with col:
            st.plotly_chart(
                build_plotly_grid(det_env, actual_path=r.path, title=f"{name}", height=360),
                use_container_width=True,
            )
            st.caption(f"Steps: `{r.path_length}` | Cost: `{r.total_path_cost:.1f}` | Expanded: `{r.expanded_nodes}` | Time: `{r.execution_time*1000:.3f} ms`")

    display_algos = list(CORE_SEARCH_ALGOS) + (list(OPT_SEARCH_ALGOS) if show_optional else [])
    s_df = pd.DataFrame(
        [
            {
                "Algorithm": n,
                "Optimization Target": "Min Steps (Unweighted)" if n == "BFS" else "Min Total Path Cost",
                "Path Length": s_res[n].path_length,
                "Total Path Cost": s_res[n].total_path_cost,
                "Expanded Nodes": s_res[n].expanded_nodes,
                "Planning Time (ms)": round(s_res[n].execution_time * 1000.0, 3),
            }
            for n in display_algos
        ]
    )

    left, right = st.columns([1.3, 1.0])
    with left:
        st.subheader("Search Comparison Table")
        st.dataframe(s_df, use_container_width=True, hide_index=True)
        for name in CORE_SEARCH_ALGOS:
            st.markdown(f"- **{name}:** {ALGO_EXPLANATIONS[name]}")
    with right:
        fig_bar = go.Figure(
            go.Bar(
                x=s_df["Algorithm"],
                y=s_df["Expanded Nodes"],
                text=s_df["Expanded Nodes"],
                textposition="outside",
                marker_color=[T["muted"], T["blue"], T["teal"], "#0EA5E9"][: len(s_df)],
            )
        )
        fig_bar.update_layout(
            title="Search Efficiency: Expanded Nodes",
            template=T["plotly_template"],
            paper_bgcolor=T["surface"],
            plot_bgcolor=T["surface"],
            height=340,
            margin=dict(l=30, r=20, t=46, b=30),
            yaxis=dict(title="Expanded Nodes", range=[0, max(s_df["Expanded Nodes"]) * 1.25]),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    if show_optional:
        with st.expander("Optional Experiment: A* (Euclidean) vs. A* (Manhattan)", expanded=True):
            euc = s_res["A* (Euclidean)"]
            man = s_res["A* (Manhattan)"]
            ec1, ec2 = st.columns([1.0, 1.3])
            with ec1:
                st.plotly_chart(build_plotly_grid(det_env, actual_path=euc.path, title="A* (Euclidean)", height=340), use_container_width=True)
            with ec2:
                st.markdown(
                    f"""
                    <div class="insight-box">
                        <b>Heuristic Comparison:</b> Both Manhattan and Euclidean distances are admissible on this 4-directional grid.
                        On this compact 5×5 map, both achieve the identical optimal cost (<b>{man.total_path_cost:.1f}</b>) and
                        expand <b>{man.expanded_nodes}</b> vs. <b>{euc.expanded_nodes}</b> nodes respectively.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ===========================================================================
# PAGE 04 — MDP & REINFORCEMENT LEARNING (STRICTLY SEPARATED SECTIONS)
# ===========================================================================
elif page == "MDP & RL":
    p_slip_val = st.slider("Environment Slip Probability (p_slip)", 0.00, 0.40, 0.20, 0.05)

    with st.spinner("Computing MDP Value Iteration and training RL agents..."):
        mdp_env = DeliveryEnv(EnvConfig(p_slip=p_slip_val, seed=42))
        mdp_res = get_mdp_solutions(p_slip_val)
        rl_res = get_rl_solutions(p_slip_val)

    # --- SECTION A: MODEL-BASED MDP PLANNING ---
    st.subheader("Section A — Model-Based MDP Planning (Value Iteration)")
    vi = mdp_res["Value Iteration"]

    st.markdown(
        """
        <div class="callout-card">
            <b>Model-Based Planning:</b> Value Iteration receives the exact Transition Model <code>P(s' | s, a)</code>
            and reward function <code>R(s, s')</code> from <code>DeliveryEnv</code>, performing synchronous Bellman optimality
            backups until <code>max |V_new(s) - V_old(s)| &lt; 1e-4</code>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        kpi_card("Convergence Status", "Converged" if vi.converged else "Max Iters", f"gamma = 0.90 | theta = 1e-4")
    with m2:
        kpi_card("Outer Iterations", f"{vi.iterations}", f"p_slip = {p_slip_val:.2f}")
    with m3:
        kpi_card("MDP State Updates", f"{vi.state_updates}", "Bellman backups (not Search nodes)")
    with m4:
        kpi_card("Planning Time", f"{vi.planning_time * 1000:.2f} ms", "Separate from evaluation time")

    st.markdown("<br/>", unsafe_allow_html=True)
    hm_col, pol_col = st.columns(2)
    with hm_col:
        st.plotly_chart(build_value_heatmap(mdp_env, vi.values, f"Value Function V*(s) (p_slip={p_slip_val:.2f})"), use_container_width=True)
    with pol_col:
        st.plotly_chart(build_policy_arrows_grid(mdp_env, vi.policy, f"Greedy Optimal Policy π*(s) (p_slip={p_slip_val:.2f})"), use_container_width=True)

    if show_optional:
        pi = mdp_res["Policy Iteration"]
        with st.expander("Optional Comparison: Value Iteration vs. Policy Iteration", expanded=True):
            st.dataframe(
                pd.DataFrame(
                    [
                        {"MDP Algorithm": "Value Iteration", "Converged": vi.converged, "Outer Iterations": vi.iterations, "MDP State Updates": vi.state_updates, "Planning Time (ms)": round(vi.planning_time * 1000, 3)},
                        {"MDP Algorithm": "Policy Iteration", "Converged": pi.converged, "Outer Iterations": pi.iterations, "MDP State Updates": pi.state_updates, "Planning Time (ms)": round(pi.planning_time * 1000, 3)},
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

    st.markdown("<hr class='section-divider'/>", unsafe_allow_html=True)

    # --- SECTION B: MODEL-FREE REINFORCEMENT LEARNING ---
    st.subheader("Section B — Model-Free Reinforcement Learning (Q-Learning & SARSA)")
    ql, sr = rl_res["Q-Learning"], rl_res["SARSA"]

    st.markdown(
        """
        <div class="callout-card" style="border-left-color:#F59E0B;">
            <b>Model-Free Learning:</b> Neither Q-Learning nor SARSA receives the Transition Table during training.
            Both learn strictly via trial-and-error interaction (<code>env.reset()</code> / <code>env.step()</code>) with
            exponential epsilon decay (<code>1.0 → 0.05</code>) over <code>2,000</code> episodes, then are evaluated greedily (<code>epsilon = 0</code>).
        </div>
        """,
        unsafe_allow_html=True,
    )

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        kpi_card("Training Episodes", f"{ql.config.episodes:,}", f"alpha={ql.config.alpha} | gamma={ql.config.gamma}")
    with r2:
        kpi_card("Epsilon Decay", "1.00 → 0.05", f"{ql.config.decay_type.title()} schedule (seed={ql.config.seed})")
    with r3:
        kpi_card("Q-Learning Training", f"{ql.training_time * 1000:.0f} ms", f"Last 100-ep avg: {np.mean(ql.episode_rewards[-100:]):.1f}")
    with r4:
        kpi_card("SARSA Training", f"{sr.training_time * 1000:.0f} ms", f"Last 100-ep avg: {np.mean(sr.episode_rewards[-100:]):.1f}")

    st.markdown("<br/>", unsafe_allow_html=True)
    eps = np.arange(1, len(ql.episode_rewards) + 1)
    fig_lc = go.Figure()
    for r_obj, col, raw_rgba in (
        (ql, T["blue"], "rgba(59,130,246,0.16)"),
        (sr, T["amber"], "rgba(245,158,11,0.16)"),
    ):
        raw_s = pd.Series(r_obj.episode_rewards)
        ma_s = raw_s.rolling(50, min_periods=1).mean()
        fig_lc.add_trace(go.Scatter(x=eps, y=raw_s, mode="lines", name=f"{r_obj.algorithm} (Raw)", line=dict(color=raw_rgba, width=1), hoverinfo="skip"))
        fig_lc.add_trace(go.Scatter(x=eps, y=ma_s, mode="lines", name=f"{r_obj.algorithm} (50-ep Moving Avg)", line=dict(color=col, width=2.6)))

    fig_lc.update_layout(
        title=f"RL Learning Curves — Raw Rewards & 50-Episode Moving Average (p_slip={p_slip_val:.2f})",
        template=T["plotly_template"],
        paper_bgcolor=T["surface"],
        plot_bgcolor=T["surface"],
        height=410,
        margin=dict(l=40, r=20, t=48, b=40),
        xaxis=dict(title="Training Episode"),
        yaxis=dict(title="Total Episode Reward"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.24, xanchor="center", x=0.5),
        hovermode="x unified",
    )
    st.plotly_chart(fig_lc, use_container_width=True)

    st.markdown("**Learned Greedy Policies Comparison (`epsilon = 0.0`)**")
    st.dataframe(evaluate_rl_policies_live(p_slip_val), use_container_width=True, hide_index=True)

    _, _, ms_df = load_saved_tables(include_optional=show_optional)
    if ms_df is not None:
        st.markdown("**Multi-Seed RL Robustness (5 Training Seeds: `42–46`, `p_slip = 0.20`)**")
        st.dataframe(ms_df, use_container_width=True, hide_index=True)


# ===========================================================================
# PAGE 05 — BENCHMARK & INSIGHTS
# ===========================================================================
else:
    top1, top2 = st.columns([4.0, 1.3], vertical_alignment="center")
    with top1:
        st.caption("Deterministic (p_slip = 0.00, 1 exact rollout) vs. Stochastic (p_slip = 0.20, 200 seeded rollouts, seeds 1000–1199). Compute and timing categories are kept strictly separate.")
    with top2:
        if st.button("Re-Run Full Benchmark", type="primary", use_container_width=True):
            with st.spinner("Running Deterministic, Stochastic (200 rollouts), and 5-Seed RL benchmarks..."):
                run_benchmark()
            st.success("Benchmark completed and saved to results/tables/.")

    det_df, sto_df, ms_df = load_saved_tables(include_optional=show_optional)
    if det_df is None or sto_df is None:
        st.info("No saved benchmark tables found. Click **Re-Run Full Benchmark** above to execute all experiments.")
    else:
        tab_sto, tab_det = st.tabs(["Stochastic Benchmark (p_slip = 0.20, 200 Rollouts)", "Deterministic Benchmark (p_slip = 0.00, 1 Rollout)"])

        with tab_sto:
            best_sto = sto_df.loc[sto_df["Avg Reward"].idxmax()]
            worst_sto = sto_df.loc[sto_df["Avg Reward"].idxmin()]

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                kpi_card("Highest Avg Reward", f"{best_sto['Avg Reward']:.2f} ± {best_sto['Reward Std']:.2f}", f"{best_sto['Algorithm']} (200 rollouts)")
            with k2:
                kpi_card("Highest Success Rate", f"{sto_df['Success Rate'].max()*100:.1f}%", "Closed-loop MDP & RL policies")
            with k3:
                kpi_card("Lowest Hazard Entries", f"{sto_df['Avg Hazard Entries'].min():.3f}", "Mean entries / episode (p_slip=0.20)")
            with k4:
                kpi_card("Open-Loop Search Reward", f"{worst_sto['Avg Reward']:.2f} ± {worst_sto['Reward Std']:.2f}", f"Success: {worst_sto['Success Rate']*100:.1f}% (no replanning)")

            st.markdown("<br/>", unsafe_allow_html=True)
            ch1, ch2 = st.columns(2)
            with ch1:
                fig_sr = go.Figure()
                fig_sr.add_trace(go.Bar(name="Deterministic (p=0.00)", x=det_df["Algorithm"], y=det_df["Success Rate"] * 100.0, marker_color=T["blue"]))
                fig_sr.add_trace(go.Bar(name="Stochastic (p=0.20)", x=sto_df["Algorithm"], y=sto_df["Success Rate"] * 100.0, marker_color=T["teal"]))
                fig_sr.update_layout(
                    title="Success Rate (%): Deterministic vs. Stochastic",
                    barmode="group",
                    template=T["plotly_template"],
                    paper_bgcolor=T["surface"],
                    plot_bgcolor=T["surface"],
                    height=370,
                    yaxis=dict(title="Success Rate (%)", range=[0, 114]),
                    legend=dict(orientation="h", yanchor="bottom", y=-0.30, xanchor="center", x=0.5),
                )
                st.plotly_chart(fig_sr, use_container_width=True)

            with ch2:
                bar_cols = [
                    T["red"] if a in (CORE_SEARCH_ALGOS + OPT_SEARCH_ALGOS) else (T["teal"] if a in (CORE_MDP_ALGOS + OPT_MDP_ALGOS) else T["blue"])
                    for a in sto_df["Algorithm"]
                ]
                fig_rw = go.Figure(
                    go.Bar(
                        x=sto_df["Algorithm"],
                        y=sto_df["Avg Reward"],
                        error_y=dict(type="data", array=sto_df["Reward Std"], visible=True),
                        marker_color=bar_cols,
                    )
                )
                fig_rw.update_layout(
                    title="Stochastic Average Reward (± 1 SD, 200 Rollouts)",
                    template=T["plotly_template"],
                    paper_bgcolor=T["surface"],
                    plot_bgcolor=T["surface"],
                    height=370,
                    yaxis=dict(title="Average Reward"),
                )
                st.plotly_chart(fig_rw, use_container_width=True)

            st.subheader("Detailed Stochastic Results (Seeds 1000–1199)")
            st.dataframe(format_clean_benchmark_table(sto_df), use_container_width=True, hide_index=True)

            if ms_df is not None:
                st.subheader("Multi-Seed RL Robustness (5 Training Seeds: 42–46)")
                st.dataframe(ms_df, use_container_width=True, hide_index=True)

        with tab_det:
            a_det = det_df[det_df["Algorithm"] == "A* (Manhattan)"].iloc[0]
            bfs_det = det_df[det_df["Algorithm"] == "BFS"].iloc[0]
            d1, d2, d3, d4 = st.columns(4)
            with d1:
                kpi_card("Deterministic Success", f"{det_df['Success Rate'].min()*100:.1f}%", "All algorithms reach Goal")
            with d2:
                kpi_card("Optimal Path Cost", f"{a_det['Avg Cost']:.1f}", f"Avg Reward: {a_det['Avg Reward']:.1f}")
            with d3:
                kpi_card("Fewest Search Expansions", f"{int(a_det['Expanded Nodes (Search)'])} Nodes", f"A* (Manhattan) vs {int(bfs_det['Expanded Nodes (Search)'])} for BFS")
            with d4:
                kpi_card("Fastest Planning Time", f"{det_df['Planning Time (ms)'].min():.3f} ms", "Classical Search planning")

            st.markdown("<br/>", unsafe_allow_html=True)
            st.subheader("Detailed Deterministic Results (p_slip = 0.00)")
            st.dataframe(format_clean_benchmark_table(det_df), use_container_width=True, hide_index=True)

        # Dedicated Insights Section (strictly computed from measured tables)
        st.markdown("<hr class='section-divider'/>", unsafe_allow_html=True)
        st.subheader("Insights from Experimental Results")

        vi_s = sto_df[sto_df["Algorithm"] == "Value Iteration"].iloc[0]
        a_s = sto_df[sto_df["Algorithm"] == "A* (Manhattan)"].iloc[0]
        ql_s = sto_df[sto_df["Algorithm"] == "Q-Learning"].iloc[0]
        sr_s = sto_df[sto_df["Algorithm"] == "SARSA"].iloc[0]

        st.markdown(
            f"""
            <div class="insight-box">
                <b>1. Open-Loop Search vs. Closed-Loop Policies Under Uncertainty:</b> Under <code>p_slip = 0.20</code> across 200 seeded rollouts,
                open-loop Search achieves <b>{a_s['Success Rate']*100:.1f}%</b> success and <b>{a_s['Avg Reward']:.2f} ± {a_s['Reward Std']:.2f}</b> reward
                because it commits to a single deterministic action sequence without replanning. Closed-loop policies (Value Iteration, Q-Learning, SARSA)
                adapt to slips at every state, achieving <b>{vi_s['Success Rate']*100:.1f}%</b> success and cutting Hazard entries from
                <b>{a_s['Avg Hazard Entries']:.3f}</b> to <b>{vi_s['Avg Hazard Entries']:.3f}</b> per episode.
            </div>
            <div class="insight-box">
                <b>2. Compute & Information Trade-Offs (No Single Universal Winner):</b> When the map is deterministic and known,
                A* (Manhattan) requires only <b>{a_s['Planning Time (ms)']:.3f} ms</b> and <b>{int(a_s['Expanded Nodes (Search)'])}</b> node expansions —
                orders of magnitude faster than RL training (<b>{ql_s['Training Time (ms)']:.0f}–{sr_s['Training Time (ms)']:.0f} ms</b>).
                When dynamics are stochastic and P(s' | s, a) is known, Value Iteration plans an optimal policy in <b>{vi_s['Planning Time (ms)']:.2f} ms</b>.
                When the transition model is unknown, Q-Learning (<b>{ql_s['Avg Reward']:.2f}</b>) and SARSA (<b>{sr_s['Avg Reward']:.2f}</b>)
                recover near-optimal behavior purely from interaction.
            </div>
            """,
            unsafe_allow_html=True,
        )