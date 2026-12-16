<div align="center">

# Smart Delivery Agent — AI Experimentation Platform

**A reproducible AI experimentation platform comparing Classical Search, Model-Based MDP Planning, and Model-Free Reinforcement Learning under deterministic and stochastic Gridworld dynamics.**

<p align="center">
  <a href="https://github.com/el-sayedsamir/smart-delivery-agent-ai/actions/workflows/ci.yml">
    <img src="https://github.com/el-sayedsamir/smart-delivery-agent-ai/actions/workflows/ci.yml/badge.svg" alt="CI Tests" />
  </a>
  <a href="https://www.python.org/">
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  </a>
  <a href="https://streamlit.io/">
    <img src="https://img.shields.io/badge/Streamlit-5--Page%20App-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit App" />
  </a>
  <a href="https://plotly.com/">
    <img src="https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?style=flat-square&logo=plotly&logoColor=white" alt="Plotly" />
  </a>
  <a href="#testing--reproducibility">
    <img src="https://img.shields.io/badge/Pytest-24%20Passing-10B981?style=flat-square&logo=pytest&logoColor=white" alt="Pytest 24 Passing" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/License-MIT-0D9488?style=flat-square" alt="MIT License" />
  </a>
</p>

<br />

<img src="results/figures/agent_simulation.gif" alt="Live Stochastic Simulation: Open-Loop A* vs Closed-Loop Value Iteration" width="88%" />

<p><em><strong>Live Stochastic Simulation (<code>p_slip = 0.20</code>):</strong> Open-loop A* fails when stochastic slips push it off its fixed plan, whereas Closed-loop MDP Value Iteration adapts from every state to reach the goal reliably.</em></p>

<p align="center">
  <a href="#interactive-platform--visual-gallery"><strong>Explore Platform</strong></a> ·
  <a href="#experimental-results"><strong>Benchmark Results</strong></a> ·
  <a href="#installation--quickstart"><strong>Quickstart</strong></a> ·
  <a href="#architecture--project-structure"><strong>Architecture</strong></a>
</p>

</div>

---

## Table of Contents

1. [Overview & Research Question](#overview--research-question)
2. [AI Approaches](#ai-approaches)
3. [Interactive Platform & Visual Gallery](#interactive-platform--visual-gallery)
4. [Experimental Results](#experimental-results)
5. [Installation & Quickstart](#installation--quickstart)
6. [Architecture & Project Structure](#architecture--project-structure)
7. [Testing & Reproducibility](#testing--reproducibility)
8. [Limitations, Future Work & License](#limitations-future-work--license)

---

## Overview & Research Question

> [!IMPORTANT]
> **Central Research Question:** *When does each AI decision-making paradigm work well, and where do its limitations become visible under deterministic vs. stochastic dynamics?*

### Problem & Environment
An autonomous delivery robot must navigate a fixed **5×5 Gridworld** from a Start Warehouse (`S`) to a Customer Goal (`G`) while balancing step costs, traffic congestion (`T`), one-time hazard penalties (`!`), and impassable obstacles (`#`):

```text
Row 0:  S  .  .  T  .
Row 1:  #  #  .  !  .
Row 2:  .  .  .  .  .
Row 3:  .  !  #  #  .
Row 4:  .  .  .  .  G
```

| Cell | Meaning | Search Cost | MDP / RL Reward | Environment Rule |
| :---: | :--- | :---: | :---: | :--- |
| `S` | Start Warehouse | `0` | `0` | Episode start state `(0, 0)` |
| `.` | Normal Road | `1` | `-1` | Standard step |
| `T` | Traffic Zone | `5` | `-5` | High-cost congestion cell |
| `!` | Hazard Zone | `20` | `-20` | **Charged once on entry only** (wall-bump stay-in-place incurs `-1`) |
| `#` | Obstacle | Blocked | Blocked | Impassable; agent stays in place |
| `G` | Customer Goal | `1` | `+100` | Terminal state (`V(Goal) = 0`); cost `1` keeps Manhattan distance strictly admissible |

### Deterministic vs. Stochastic Dynamics
- **Deterministic (`p_slip = 0.00`):** Every intended cardinal action (`UP`, `DOWN`, `LEFT`, `RIGHT`) succeeds with probability `1.00`.
- **Stochastic (`p_slip = 0.20`):** The intended action succeeds with probability `0.80`; each perpendicular slip occurs with probability `0.10`.
- **Why compare all three paradigms?** Classical Search, MDP Planning, and Reinforcement Learning make fundamentally different assumptions about environment knowledge and feedback—comparing them on the exact same benchmark exposes when open-loop plans break down, what a known transition model buys you, and the sample cost of learning from interaction alone.

---

## AI Approaches

### 1. Classical Search (`src/search.py`)
- **Core:** Breadth-First Search (`BFS`), Uniform-Cost Search (`UCS`), and `A*` with **Manhattan heuristic**.
- **Optional / Advanced:** `A*` with **Euclidean heuristic** (gated in the UI behind `Show Optional Algorithms`).
- **Execution:** Plans a single action sequence on the deterministic map and executes it **open-loop** (without replanning) in stochastic tests.

### 2. Model-Based Planning — MDP (`src/mdp.py`)
- **Core:** **Value Iteration** ($\gamma = 0.99$, $\theta = 10^{-6}$).
- **Optional / Advanced:** **Policy Iteration** (verified equivalent to Value Iteration in unit tests).
- **Execution:** Uses the exact known Transition Model $P(s' \mid s, a)$ to compute a **closed-loop** optimal policy $\pi^*(s)$ covering every reachable state.

### 3. Model-Free Reinforcement Learning (`src/rl.py`)
- **Core:** Tabular **Q-Learning** (off-policy) and **SARSA** (on-policy) with $\epsilon$-greedy exploration and decay over 2,000 episodes.
- **Execution:** Learns strictly through `reset()` / `step()` environment interaction **without ever receiving the Transition Table**, then deploys a **closed-loop** greedy policy.

### Paradigm Comparison

| Paradigm | Core Algorithms | Knowledge Available | Planning / Learning Mode | Stochastic Behavior (`p_slip = 0.20`) |
| :--- | :--- | :--- | :--- | :--- |
| **Classical Search** | BFS, UCS, A* (Manhattan) | Known map & deterministic step costs | Single upfront graph search | **Fragile (Open-loop):** slips derail fixed plan |
| **Model-Based MDP** | Value Iteration | Full Transition Model $P(s' \mid s, a)$ & rewards | Dynamic programming (Bellman updates) | **Robust (Closed-loop):** recovers from any state |
| **Model-Free RL** | Q-Learning, SARSA | Environment interaction only (no model) | Trial-and-error TD learning | **Robust (Closed-loop):** matches MDP after training |

---

## Interactive Platform & Visual Gallery

The project ships with a **5-page Streamlit & Plotly analytical platform** (`app.py`) featuring Dark Navy / Light Neutral theme switching, a sidebar `Show Optional Algorithms` toggle, and strict separation from `src/`:

| Page | Key Analytical Capabilities |
| :--- | :--- |
| **01 — Overview** | Central research question, 3 paradigm cards, scenario-attributed KPIs synced to saved CSVs, and data-driven Key Findings |
| **02 — Environment Lab** | Interactive 5×5 Gridworld with **Planned Path vs. Actual Trajectory**, live telemetry, **Play / Step Forward / Reset / Scrubber**, and run history |
| **03 — Search Algorithms** | Side-by-side `BFS`, `UCS`, and `A*` grids, optional explored-node overlays, and step-count vs. path-cost optimality comparison |
| **04 — MDP & RL** | Visually separated **Value Function Heatmap + Policy Arrows** (MDP) and **Raw + 50-Ep Moving Average Learning Curves** (Q-Learning vs. SARSA) |
| **05 — Benchmark & Insights** | Separate Deterministic & Stochastic tabs, Mean ± Std tables, separated compute timings, and dynamic **Insights from Experimental Results** |

### Publication-Ready Analytical Figures (`results/figures/`)

<table>
  <tr>
    <td width="50%" align="center">
      <img src="results/figures/path_visualization.png" alt="Classical Search Comparison" width="100%" />
      <br /><sub><strong>Figure 1 — Classical Search:</strong> Optimal paths and node expansion across BFS, UCS, and A*.</sub>
    </td>
    <td width="50%" align="center">
      <img src="results/figures/value_function_heatmap.png" alt="MDP Value Function Heatmap" width="100%" />
      <br /><sub><strong>Figure 2 — MDP Planning:</strong> Converged Value Function <code>V*(s)</code> heatmap and greedy policy arrows.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="results/figures/rl_learning_curve.png" alt="RL Learning Curves" width="100%" />
      <br /><sub><strong>Figure 3 — Model-Free RL:</strong> Episode reward trajectories and moving averages for Q-Learning vs. SARSA.</sub>
    </td>
    <td width="50%" align="center">
      <img src="results/figures/stochastic_benchmark_comparison.png" alt="Stochastic Benchmark Comparison" width="100%" />
      <br /><sub><strong>Figure 4 — Benchmark Comparison:</strong> Empirical performance across all paradigms under <code>p_slip = 0.20</code>.</sub>
    </td>
  </tr>
</table>

---

## Experimental Results

All figures below are generated directly from `python -m src.evaluate` and saved in `results/tables/`. **Planning Time**, **Training Time**, and **Evaluation Time** are strictly separated.

### 1. Stochastic Benchmark (`p_slip = 0.20`, 200 Rollouts, Seeds `1000–1199`)

#### 1A. Empirical Performance

| Algorithm | Success Rate | Avg Reward (Mean ± Std) | Avg Cost (Mean ± Std) | Avg Steps | Hazards |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **BFS** *(open-loop)* | `16.5%` | `-1.86 ± 43.27` | `18.52 ± 11.79` | `8.00 ± 0.00` | `0.475` |
| **UCS** *(open-loop)* | `16.5%` | `-1.86 ± 43.27` | `18.52 ± 11.79` | `8.00 ± 0.00` | `0.475` |
| **A\* (Manhattan)** *(open-loop)* | `16.5%` | `-1.86 ± 43.27` | `18.52 ± 11.79` | `8.00 ± 0.00` | `0.475` |
| **A\* (Euclidean)** *(optional)* | `16.5%` | `-1.86 ± 43.27` | `18.52 ± 11.79` | `8.00 ± 0.00` | `0.475` |
| **Value Iteration** | **`100.0%`** | **`84.99 ± 11.60`** | **`16.01 ± 11.60`** | `10.61 ± 2.34` | **`0.255`** |
| **Policy Iteration** *(optional)* | **`100.0%`** | **`84.99 ± 11.60`** | **`16.01 ± 11.60`** | `10.61 ± 2.34` | **`0.255`** |
| **Q-Learning** *(seed 42)* | **`100.0%`** | `84.73 ± 12.22` | `16.27 ± 12.22` | `10.61 ± 2.34` | **`0.255`** |
| **SARSA** *(seed 42)* | **`100.0%`** | **`84.99 ± 11.60`** | **`16.01 ± 11.60`** | `10.61 ± 2.34` | **`0.255`** |

#### 1B. Computational Effort & Timing (Stochastic)

| Algorithm | Effort Metric | Planning Time | Training Time | Evaluation Time |
| :--- | :--- | :---: | :---: | :---: |
| **BFS** | `20` Expanded Nodes | `0.130 ms` | — | `40.296 ms` |
| **UCS** | `16` Expanded Nodes | `0.100 ms` | — | `33.832 ms` |
| **A\* (Manhattan)** | `9` Expanded Nodes | `0.064 ms` | — | `34.017 ms` |
| **A\* (Euclidean)** *(optional)* | `9` Expanded Nodes | `0.061 ms` | — | `33.825 ms` |
| **Value Iteration** | `28` iters / `560` state updates | `11.146 ms` | — | `43.314 ms` |
| **Policy Iteration** *(optional)* | `6` iters / `6,640` state updates | `30.966 ms` | — | `43.263 ms` |
| **Q-Learning** *(seed 42)* | `2,000` episodes | — | `1,284.710 ms` | `42.601 ms` |
| **SARSA** *(seed 42)* | `2,000` episodes | — | `1,477.275 ms` | `42.964 ms` |

> [!NOTE]
> **Empirical vs. Theoretical Validation:** Under `p_slip = 0.20`, an 8-step open-loop plan succeeds without slipping with exact theoretical probability $0.8^8 \approx 16.78\%$. The measured empirical success rate across 200 rollouts is **`16.5%`** (33 / 200), directly validating the stochastic dynamics.

### 2. Deterministic Benchmark (`p_slip = 0.00`, 1 Rollout)

All 8 algorithms reach the optimal solution (**`100.0%` Success**, **`93.0` Reward**, **`8.0` Cost**, **`8.0` Steps**, **`0.0` Hazards**), differing strictly in computational cost:

| Algorithm | Effort Metric | Planning Time | Training Time | Evaluation Time |
| :--- | :--- | :---: | :---: | :---: |
| **BFS** | `20` Expanded Nodes | `0.130 ms` | — | `0.494 ms` |
| **UCS** | `16` Expanded Nodes | `0.100 ms` | — | `0.459 ms` |
| **A\* (Manhattan)** | `9` Expanded Nodes | `0.064 ms` | — | `0.416 ms` |
| **A\* (Euclidean)** *(optional)* | `9` Expanded Nodes | `0.061 ms` | — | `0.244 ms` |
| **Value Iteration** | `9` iters / `180` state updates | `2.962 ms` | — | `0.240 ms` |
| **Policy Iteration** *(optional)* | `8` iters / `2,100` state updates | `9.238 ms` | — | `0.673 ms` |
| **Q-Learning** | `2,000` episodes | — | `1,299.103 ms` | `0.244 ms` |
| **SARSA** | `2,000` episodes | — | `1,209.213 ms` | `0.237 ms` |

### 3. Multi-Seed RL Robustness (5 Training Seeds: `42, 43, 44, 45, 46`, `p_slip = 0.20`)

| Algorithm | Mean Success Rate | Mean Reward (Across Seeds) | Mean Hazards | Mean Training Time |
| :--- | :---: | :---: | :---: | :---: |
| **Q-Learning** | **`100.0%`** | `84.25 ± 1.22` | `0.254` | `1,197.2 ms` |
| **SARSA** | **`100.0%`** | **`84.89 ± 0.13`** | `0.255` | `1,366.7 ms` |

### Key Findings
- **Deterministic Efficiency:** Classical Search—specifically `A* (Manhattan)`—is the fastest paradigm in deterministic settings (`0.064 ms`, `9` expanded nodes vs. `20` for BFS), achieving the exact optimal cost (`8.0`) with minimal overhead.
- **Stochastic Fragility of Open-Loop Plans:** Without replanning, Search collapses from `100.0%` to `16.5%` success and incurs nearly double the hazard entries (`0.475` vs. `0.255`).
- **Closed-Loop Recovery & Cost Trade-off:** Both MDP Value Iteration and Model-Free RL achieve `100.0%` stochastic success, but Value Iteration plans in **`11.15 ms`** using the known model, whereas RL requires **`~1.2–1.5 s`** of interaction (2,000 episodes) to converge to comparable policy quality.
- **On-Policy Stability:** Across 5 independent training seeds, `SARSA` exhibits tighter reward variance (`± 0.13`) than `Q-Learning` (`± 1.22`) under stochastic slip risk.

---

## Installation & Quickstart

### Requirements
- Python `3.10+`
- Dependencies listed in `requirements.txt` (`numpy`, `pandas`, `matplotlib`, `pytest`, `streamlit`, `plotly`, `pillow`)

### Setup & Execution

```bash
# 1. Clone the repository
git clone [https://github.com/el-sayedsamir/smart-delivery-agent-ai.git](https://github.com/el-sayedsamir/smart-delivery-agent-ai.git)
cd smart-delivery-agent-ai

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the automated test suite (24 unit tests)
pytest -q

# 5. Reproduce all benchmark tables & 300-DPI figures
python -m src.evaluate

# 6. Regenerate the side-by-side simulation GIF
python -m src.generate_gif

# 7. Launch the interactive 5-page Streamlit platform
streamlit run app.py
```

---

## Architecture & Project Structure

```mermaid
flowchart TD
    ENV["Gridworld Environment (src/environment.py)"]
    ENV --> SEARCH["Classical Search (src/search.py)<br/>BFS / UCS / A*"]
    ENV --> MDP["Model-Based Planning (src/mdp.py)<br/>Value & Policy Iteration"]
    ENV --> RL["Model-Free RL (src/rl.py)<br/>Q-Learning & SARSA"]

    SEARCH --> EVAL["Evaluation Engine (src/evaluate.py)"]
    MDP --> EVAL
    RL --> EVAL

    SEARCH --> GIF["Simulation GIF (src/generate_gif.py)"]
    MDP --> GIF

    EVAL --> RES["Benchmark Results & Figures (results/)"]
    GIF --> RES

    RES --> UI["5-Page Streamlit Platform (app.py)"]
    ENV --> UI
```

```text
smart-delivery-agent-ai/
├── .github/workflows/
│   └── ci.yml                    # Automated pytest CI workflow on push & PR
├── app.py                        # 5-page interactive Streamlit + Plotly platform
├── src/
│   ├── environment.py            # 5x5 Gridworld, transition dynamics, reward rules
│   ├── search.py                 # BFS, UCS, A* (Manhattan & optional Euclidean)
│   ├── mdp.py                    # Value Iteration, optional Policy Iteration
│   ├── rl.py                     # Tabular Q-Learning & SARSA with epsilon decay
│   ├── evaluate.py               # Reproducible benchmark runner & 300-DPI charts
│   └── generate_gif.py           # Side-by-side Open-Loop vs Closed-Loop GIF generator
├── tests/
│   ├── test_environment.py       # 7 tests: transitions, slip probabilities, hazard rule
│   ├── test_search.py            # 6 tests: optimality, exhaustive Manhattan admissibility
│   ├── test_mdp.py               # 6 tests: Bellman convergence, VI vs PI equivalence
│   └── test_rl.py                # 5 tests: TD updates, terminal target, convergence
├── results/
│   ├── raw/                      # Per-rollout CSV logs & RL episode histories
│   ├── tables/                   # Deterministic, Stochastic & Multi-Seed summary CSVs
│   └── figures/                  # Publication-ready PNG figures & simulation GIF
├── pytest.ini                    # Pytest configuration
├── requirements.txt              # Runtime & UI dependencies
└── LICENSE                       # MIT License
```

---

## Testing & Reproducibility

- **Automated Verification (`pytest -q`):** **24 unit & invariant tests** covering environment dynamics (`7`), search optimality & exhaustive Manhattan admissibility (`6`), MDP convergence & VI/PI equivalence (`6`), and RL tabular learning (`5`). Executed automatically via GitHub Actions on every push and pull request.
- **Deterministic Seeding:** All stochastic rollouts (seeds `1000–1199`) and multi-seed RL runs (seeds `42–46`) use explicit `numpy.random.Generator` instances.
- **Strict Information Boundaries:** Search receives only deterministic grid costs; MDP receives the transition model; RL interacts exclusively via `reset()` and `step()` without access to the transition table.

---

## Limitations, Future Work & License

### Current Limitations
- **Tabular Discrete State Space:** Experiments evaluate a fixed 5×5 Gridworld (25 states) rather than large or continuous state spaces.
- **Open-Loop Search Baseline:** Classical Search executes without online replanning by design to isolate open-loop fragility; closed-loop replanning (re-running A* after slips) is not included in the benchmark.

### Future Improvements *(Planned — Not Yet Implemented)*
- Online replanning baseline (`A*` with replanning after stochastic slips) to compare replanning latency against MDP policies.
- Function approximation (`DQN`) for larger, procedurally generated grid maps.
- Exportable experiment bundles (CSV + JSON metadata) directly from the Streamlit UI.

### License & Author
Distributed under the **MIT License** — see [`LICENSE`](LICENSE) for details.

Developed by **El-Sayed Samir Farag** · Artificial Intelligence Course Project, Tanta University  
Repository: [github.com/el-sayedsamir/smart-delivery-agent-ai](https://github.com/el-sayedsamir/smart-delivery-agent-ai)