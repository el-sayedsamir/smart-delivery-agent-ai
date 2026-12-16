<div align="center">

# Smart Delivery Agent — AI Experimentation Platform

**A Reproducible Comparative Study of Classical Search, Model-Based MDP Planning, and Model-Free Reinforcement Learning under Deterministic and Stochastic Dynamics**

[[https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white]](https://www.python.org/)
[[https://img.shields.io/badge/Streamlit-Interactive%20Platform-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white]](https://streamlit.io/)
[[https://img.shields.io/badge/Plotly-Visual%20Analytics-3F4F75?style=for-the-badge&logo=plotly&logoColor=white]](https://plotly.com/)
[[https://img.shields.io/badge/Pytest-24%2F24%20Passing-10B981?style=for-the-badge&logo=pytest&logoColor=white]](#verification--testing)
[[https://img.shields.io/badge/Seeds-Fixed%20NumPy%20RNG-0D9488?style=for-the-badge]](#experimental-rigor--fairness)

<br />

<img src="results/figures/agent_simulation.gif" alt="Open-Loop A* vs Closed-Loop MDP Value Iteration under Stochastic Dynamics" width="88%" />

<p><em>Side-by-side simulation under stochastic dynamics (<code>p_slip = 0.20</code>): Open-loop A* fails upon slipping off its fixed plan, while Closed-loop Value Iteration adapts from every state to reach the goal reliably.</em></p>

[Overview](#overview) •
[Interactive Platform](#interactive-ai-experimentation-platform) •
[Environment & Math](#environment-specification) •
[Benchmark Results](#verified-benchmark-results) •
[Visual Gallery](#visual-gallery) •
[Quickstart](#quickstart)

</div>

---

## Overview

> **Central Research Question:** *When does each AI decision-making paradigm work well, and where do its limitations become visible under deterministic vs. stochastic dynamics?*

This project implements a modular, scientifically rigorous AI experimentation suite comparing three foundational decision-making paradigms on a custom **5×5 Smart Delivery Gridworld** with traffic congestion, one-time hazard penalties, impassable obstacles, and configurable transition uncertainty (`p_slip`):

| Paradigm | Core Algorithms | Optional / Advanced | Environment Knowledge | Execution Mode |
| :--- | :--- | :--- | :--- | :--- |
| **Classical Search** | `BFS`, `UCS`, `A* (Manhattan)` | `A* (Euclidean)` | Known deterministic map & step costs | **Open-loop** (plans once; no replanning) |
| **Model-Based Planning (MDP)** | `Value Iteration` | `Policy Iteration` | Known Transition Model $P(s' \mid s, a)$ & rewards | **Closed-loop** greedy policy $\pi^*(s)$ |
| **Model-Free Reinforcement Learning** | `Q-Learning`, `SARSA` | — | **Interaction only** (`reset()` / `step()`); no transition table | **Closed-loop** learned policy $\pi_Q(s)$ |

### Executive Snapshot

All headline metrics below are generated directly from reproducible benchmark runs (`src/evaluate.py`):

| Metric | Value | Algorithm & Scenario Context |
| :--- | :---: | :--- |
| **Closed-Loop Stochastic Success** | **100.0%** | Value Iteration, Q-Learning & SARSA (`p_slip = 0.20`, 200 seeded rollouts) |
| **Open-Loop Search Stochastic Success** | **16.5%** | BFS, UCS & A* (`p_slip = 0.20`, 200 rollouts; theoretical $0.8^8 = 16.78\%$) |
| **Most Node-Efficient Optimal Search** | **9 Nodes** | A* (Manhattan) in `0.064 ms` planning time (vs. 16 UCS, 20 BFS) |
| **Best Multi-Seed RL Stability** | **84.89 ± 0.13** | SARSA mean reward across 5 training seeds (`42–46`, `p_slip = 0.20`) |
| **Automated Verification** | **24 / 24** | Passing unit & invariant tests (`pytest -q`) covering all modules |

---

## Interactive AI Experimentation Platform

The project includes a 5-page analytical web application built with **Streamlit** and **Plotly** (`app.py`), strictly decoupled from the core algorithms in `src/`:

- **Global Controls & Theme Engine:** Dynamic **Dark Navy / Light Neutral** theme switching, unified Plotly chart templates, a sidebar **Show Optional Algorithms** toggle (`A* Euclidean`, `Policy Iteration`) to keep core comparisons uncluttered, and one-click **Restore Defaults**.
- **Page 01 — Overview:** Research question, three distinct AI paradigm cards, scenario-attributed KPI cards synced directly with saved benchmarks, and data-driven Key Findings.
- **Page 02 — Environment Lab:** Interactive 5×5 Gridworld simulator with distinct **Planned Path** vs. **Actual Trajectory** overlays, live telemetry (`Position`, `Step`, `Accumulated Cost`, `Scenario`, `Slip Probability`), **Run / Play / Step Forward / Reset / Scrubber** controls, and run history.
- **Page 03 — Search Algorithms:** Side-by-side comparison of `BFS`, `UCS`, and `A* (Manhattan)` with optional explored-node overlays, unified metrics table (`Path Length`, `Total Path Cost`, `Expanded Nodes`, `Planning Time`), and explicit distinction between step-count optimality and path-cost optimality.
- **Page 04 — MDP & RL:** Strict visual and metric separation between Model-Based Planning (**Value Function Heatmap** + dedicated **Greedy Policy Arrows** + iterations/state updates/planning time) and Model-Free Learning (**Raw Episode Rewards + 50-Episode Moving Average** for `Q-Learning` vs. `SARSA`, epsilon decay, training time, and learned-policy comparison table).
- **Page 05 — Benchmark & Insights:** Dedicated **Deterministic** vs. **Stochastic** tabs with Mean ± Std tables, rollout counts and random seeds, separated computational timing (`Planning`, `Training`, `Evaluation`), interactive comparison charts, and dynamically computed **Insights from Experimental Results**.

---

## Environment Specification

The delivery robot operates on a fixed **5×5 Gridworld** with 4 cardinal actions (`UP`, `DOWN`, `LEFT`, `RIGHT`):

```text
Row 0:  S  .  .  T  .
Row 1:  #  #  .  !  .
Row 2:  .  .  .  .  .
Row 3:  .  !  #  #  .
Row 4:  .  .  .  .  G
```

| Symbol | Cell Type | Search Step Cost | MDP / RL Reward | Behavioral Rule |
| :---: | :--- | :---: | :---: | :--- |
| `S` | Start Warehouse | `0` (initial) | `0` (initial) | Episode start state `(0, 0)` |
| `.` | Normal Road | `1` | `-1` | Standard traversal |
| `T` | Traffic Zone | `5` | `-5` | High-cost congestion cell |
| `!` | Hazard Zone | `20` | `-20` | **Charged once on entry only**; staying in place after a wall collision incurs `-1` |
| `#` | Obstacle | Impassable | Impassable | Collision keeps the agent in its current state |
| `G` | Customer Goal | `1` | `+100` | Terminal state (`V(Goal) = 0`); cost `1` preserves strict admissibility of Manhattan distance |

- **Deterministic Mode (`p_slip = 0.00`):** Intended action succeeds with probability `1.00`.
- **Stochastic Mode (`p_slip = 0.20`):** Intended action succeeds with probability `0.80`; each perpendicular slip occurs with probability `0.10`.
- **Episode Truncation:** Episodes terminate on reaching `G` or truncate at `max_steps = 200` (no TD bootstrapping on terminal or truncated transitions).

<details>
<summary><strong>Mathematical Formulations (Click to expand)</strong></summary>

1. **A\* Evaluation Function:**
   $$f(n) = g(n) + h(n), \quad h_{\text{Manhattan}}(s) = \vert{}r_s - r_G\vert{} + \vert{}c_s - c_G\vert{}$$
   Since every step cost satisfies $c(s, a, s') \ge 1$ (including entering `G`), $h_{\text{Manhattan}}$ is strictly **admissible** and **consistent**.

2. **Bellman Optimality Update (Value Iteration, $\gamma = 0.99$, $\theta = 10^{-6}$):**
   $$V_{k+1}(s) = \max_{a \in \mathcal{A}} \sum_{s'} P(s' \mid s, a)\big[R(s, a, s') + \gamma V_k(s')\big], \quad V(s_{\text{Goal}}) = 0$$

3. **Q-Learning (Off-Policy TD Control):**
   $$Q(s, a) \leftarrow Q(s, a) + \alpha \Big[r + \gamma \max_{a'} Q(s', a') - Q(s, a)\Big]$$

4. **SARSA (On-Policy TD Control):**
   $$Q(s, a) \leftarrow Q(s, a) + \alpha \Big[r + \gamma Q(s', a') - Q(s, a)\Big]$$

</details>

---

## Architecture & Repository Structure

```mermaid
flowchart LR
    ENV["src/environment.py<br/>5x5 Gridworld & Dynamics"]
    SEARCH["src/search.py<br/>BFS / UCS / A*"]
    MDP["src/mdp.py<br/>Value & Policy Iteration"]
    RL["src/rl.py<br/>Q-Learning & SARSA"]
    EVAL["src/evaluate.py<br/>Benchmarks & 300-DPI Figures"]
    GIF["src/generate_gif.py<br/>Animated Comparison GIF"]
    UI["app.py<br/>5-Page Streamlit + Plotly UI"]

    ENV --> SEARCH
    ENV --> MDP
    ENV --> RL
    SEARCH & MDP & RL --> EVAL
    SEARCH & MDP --> GIF
    EVAL --> UI
    ENV & SEARCH & MDP & RL --> UI
```

```text
smart-delivery-agent-ai/
├── app.py                        # 5-page interactive Streamlit AI Experimentation Platform
├── src/
│   ├── environment.py            # Gridworld dynamics, reward rules, transition model
│   ├── search.py                 # BFS, UCS, A* (Manhattan & Euclidean heuristics)
│   ├── mdp.py                    # Value Iteration, Policy Iteration, greedy policy extraction
│   ├── rl.py                     # Tabular Q-Learning & SARSA with epsilon decay
│   ├── evaluate.py               # Reproducible benchmark runner & 300-DPI figure generator
│   └── generate_gif.py           # Side-by-side Open-Loop A* vs Closed-Loop MDP GIF generator
├── tests/
│   ├── test_environment.py       # 7 tests: dynamics, slip probabilities, hazard-entry rule
│   ├── test_search.py            # 6 tests: optimality, exhaustive Manhattan admissibility
│   ├── test_mdp.py               # 6 tests: Bellman convergence, VI vs PI equivalence
│   └── test_rl.py                # 5 tests: tabular updates, terminal target, convergence
├── results/
│   ├── raw/                      # Per-rollout CSV logs & RL episode histories
│   ├── tables/                   # Deterministic, Stochastic, and Multi-Seed summary CSVs
│   └── figures/                  # Publication-ready PNG figures & simulation GIF
├── pytest.ini                    # Pytest path and discovery configuration
└── requirements.txt              # Python dependencies
```

---

## Verified Benchmark Results

### 1. Stochastic Benchmark (`p_slip = 0.20`, 200 Rollouts, Seeds `1000–1199`)

| Algorithm | Scope | Success Rate | Avg Reward (Mean ± Std) | Avg Cost (Mean ± Std) | Avg Steps (Mean ± Std) | Hazard Entries | Effort Metric | Plan / Train Time | Eval Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **BFS** *(open-loop)* | Core | 16.5% | `-1.86 ± 43.27` | `18.52 ± 11.79` | `8.00 ± 0.00` | `0.475` | `20` nodes | `0.130 ms` (Plan) | `40.296 ms` |
| **UCS** *(open-loop)* | Core | 16.5% | `-1.86 ± 43.27` | `18.52 ± 11.79` | `8.00 ± 0.00` | `0.475` | `16` nodes | `0.100 ms` (Plan) | `33.832 ms` |
| **A\* (Manhattan)** *(open-loop)* | Core | 16.5% | `-1.86 ± 43.27` | `18.52 ± 11.79` | `8.00 ± 0.00` | `0.475` | `9` nodes | `0.064 ms` (Plan) | `34.017 ms` |
| **A\* (Euclidean)** *(open-loop)* | Optional | 16.5% | `-1.86 ± 43.27` | `18.52 ± 11.79` | `8.00 ± 0.00` | `0.475` | `9` nodes | `0.061 ms` (Plan) | `33.825 ms` |
| **Value Iteration** | Core | **100.0%** | **`84.99 ± 11.60`** | **`16.01 ± 11.60`** | `10.61 ± 2.34` | **`0.255`** | `28` iters / `560` updates | `11.146 ms` (Plan) | `43.314 ms` |
| **Policy Iteration** | Optional | **100.0%** | **`84.99 ± 11.60`** | **`16.01 ± 11.60`** | `10.61 ± 2.34` | **`0.255`** | `6` iters / `6,640` updates | `30.966 ms` (Plan) | `43.263 ms` |
| **Q-Learning** *(seed 42)* | Core | **100.0%** | `84.73 ± 12.22` | `16.27 ± 12.22` | `10.61 ± 2.34` | **`0.255`** | `2,000` episodes | `1,284.710 ms` (Train) | `42.601 ms` |
| **SARSA** *(seed 42)* | Core | **100.0%** | **`84.99 ± 11.60`** | **`16.01 ± 11.60`** | `10.61 ± 2.34` | **`0.255`** | `2,000` episodes | `1,477.275 ms` (Train) | `42.964 ms` |

> **Analytical Validation:** Because open-loop Search commits to an 8-step plan without replanning, the exact probability of zero slips across 8 steps under `p_slip = 0.20` is $0.8^8 \approx 16.78\%$, closely matching the empirical `16.5%` (33 / 200 rollouts).

### 2. Deterministic Benchmark (`p_slip = 0.00`, 1 Rollout)

All 8 algorithms achieve **100.0% Success**, **Avg Reward = `93.0`**, **Avg Cost = `8.0`**, **Avg Steps = `8.0`**, and **`0.0` Hazard Entries**, differing strictly in computational effort:

| Algorithm | Scope | Computational Effort | Plan / Train Time | Eval Time |
| :--- | :---: | :--- | :---: | :---: |
| **BFS** | Core | `20` Expanded Nodes | `0.130 ms` (Plan) | `0.494 ms` |
| **UCS** | Core | `16` Expanded Nodes | `0.100 ms` (Plan) | `0.459 ms` |
| **A\* (Manhattan)** | Core | `9` Expanded Nodes | `0.064 ms` (Plan) | `0.416 ms` |
| **A\* (Euclidean)** | Optional | `9` Expanded Nodes | `0.061 ms` (Plan) | `0.244 ms` |
| **Value Iteration** | Core | `9` Iterations / `180` State Updates | `2.962 ms` (Plan) | `0.240 ms` |
| **Policy Iteration** | Optional | `8` Iterations / `2,100` State Updates | `9.238 ms` (Plan) | `0.673 ms` |
| **Q-Learning** | Core | `2,000` Episodes | `1,299.103 ms` (Train) | `0.244 ms` |
| **SARSA** | Core | `2,000` Episodes | `1,209.213 ms` (Train) | `0.237 ms` |

### 3. Multi-Seed RL Robustness (5 Training Seeds: `42, 43, 44, 45, 46`, `p_slip = 0.20`)

| Algorithm | Mean Success Rate | Mean Reward (Across Seeds) | Mean Hazard Entries | Mean Training Time |
| :--- | :---: | :---: | :---: | :---: |
| **Q-Learning** | **100.0%** | `84.25 ± 1.22` | `0.254` | `1,197.2 ms` |
| **SARSA** | **100.0%** | **`84.89 ± 0.13`** | `0.255` | `1,366.7 ms` |

---

## Visual Gallery

<table>
  <tr>
    <td width="50%" align="center">
      <img src="results/figures/path_visualization.png" alt="Classical Search Path Comparison" width="100%" />
      <br /><sub><strong>Figure 1:</strong> Classical Search comparison (BFS, UCS, A*)</sub>
    </td>
    <td width="50%" align="center">
      <img src="results/figures/value_function_heatmap.png" alt="MDP Value Function Heatmap and Greedy Policy" width="100%" />
      <br /><sub><strong>Figure 2:</strong> Value Iteration heatmap V*(s) &amp; greedy policy arrows</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="results/figures/rl_learning_curve.png" alt="Q-Learning vs SARSA Learning Curves" width="100%" />
      <br /><sub><strong>Figure 3:</strong> Model-free RL learning curves (Q-Learning vs. SARSA)</sub>
    </td>
    <td width="50%" align="center">
      <img src="results/figures/stochastic_benchmark_comparison.png" alt="Stochastic Benchmark Comparison" width="100%" />
      <br /><sub><strong>Figure 4:</strong> Stochastic benchmark performance across all paradigms</sub>
    </td>
  </tr>
</table>

---

## Quickstart

```bash
# 1. Clone the repository
git clone [https://github.com/el-sayedsamir/smart-delivery-agent-ai.git](https://github.com/el-sayedsamir/smart-delivery-agent-ai.git)
cd smart-delivery-agent-ai

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the automated verification suite (24 tests)
pytest -q

# 4. Reproduce all CSV benchmarks & 300-DPI figures
python -m src.evaluate

# 5. Regenerate the side-by-side simulation GIF
python -m src.generate_gif

# 6. Launch the interactive Streamlit platform
streamlit run app.py
```

---

## Experimental Rigor & Fairness

- **Strict Information Boundaries:** Classical Search uses deterministic grid costs; MDP solvers receive the exact transition model; RL agents interact strictly through `reset()` and `step()` with zero access to transition probabilities.
- **Unconflated Metrics:** `Planning Time` (Search/MDP), `Training Time` (RL), and `Evaluation Time` (rollouts) are always reported independently. Search `Expanded Nodes` are never conflated with MDP `State Updates`.
- **Reproducibility:** Every stochastic rollout and RL training run is seeded via `numpy.random.Generator`, ensuring exact reproducibility of all reported tables and figures.
- **Honest Scope & Limitations:** Experiments use a discrete tabular 5×5 state space (25 states) without function approximation (DQN) or online replanning for Search (`A*` replanning would mitigate open-loop failure at the cost of repeated planning).

---

<div align="center">

Developed by **El-Sayed Samir Farag** · Artificial Intelligence Course Project, Tanta University  
[GitHub Repository](https://github.com/el-sayedsamir/smart-delivery-agent-ai)

</div>