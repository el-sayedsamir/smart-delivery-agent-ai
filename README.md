<div align="center">

# Smart Delivery Agent — AI Experimentation Platform

**Comparing Classical Search, Model-Based MDP Planning, and Model-Free Reinforcement Learning under Deterministic & Stochastic Dynamics**

<br />

<a href="https://github.com/el-sayedsamir/smart-delivery-agent-ai/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/el-sayedsamir/smart-delivery-agent-ai/ci.yml?branch=main&style=for-the-badge&logo=githubactions&logoColor=white&label=CI%20Tests" alt="CI Tests" /></a>
<a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" /></a>
<a href="https://streamlit.io/"><img src="https://img.shields.io/badge/Streamlit-5--Page%20UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" /></a>
<a href="https://plotly.com/"><img src="https://img.shields.io/badge/Plotly-Analytics-3F4F75?style=for-the-badge&logo=plotly&logoColor=white" alt="Plotly" /></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0D9488?style=for-the-badge" alt="MIT License" /></a>

<br /><br />

<img src="results/figures/agent_simulation.gif" alt="Open-Loop A* vs Closed-Loop MDP Value Iteration under Stochastic Dynamics" width="88%" />

<sub><strong>Live Stochastic Simulation (<code>p_slip = 0.20</code>):</strong> Open-loop A* fails once a slip pushes it off its fixed plan, while Closed-loop Value Iteration adapts from every state to reach the goal reliably.</sub>

<br /><br />

<a href="#overview"><img src="https://img.shields.io/badge/Overview-1E293B?style=flat-square" alt="Overview" /></a>
<a href="#ai-paradigms"><img src="https://img.shields.io/badge/AI%20Paradigms-1E293B?style=flat-square" alt="AI Paradigms" /></a>
<a href="#interactive-platform--visuals"><img src="https://img.shields.io/badge/Platform%20%26%20Visuals-1E293B?style=flat-square" alt="Platform & Visuals" /></a>
<a href="#experimental-results"><img src="https://img.shields.io/badge/Benchmarks-0D9488?style=flat-square" alt="Benchmarks" /></a>
<a href="#quickstart"><img src="https://img.shields.io/badge/Quickstart-2563EB?style=flat-square" alt="Quickstart" /></a>
<a href="#architecture"><img src="https://img.shields.io/badge/Architecture-1E293B?style=flat-square" alt="Architecture" /></a>

</div>

---

## Overview

> [!IMPORTANT]
> **Research Question:** *When does each AI decision-making paradigm work well, and where do its limitations become visible under deterministic vs. stochastic dynamics?*

An autonomous delivery agent navigates a fixed **5×5 Gridworld** (`4` cardinal actions) under **Deterministic** (`p_slip = 0.00`) and **Stochastic** (`p_slip = 0.20`: `80%` intended, `10%` each perpendicular slip) dynamics:

<table>
  <tr>
    <td width="34%" align="center">

```text
Row 0:  S  .  .  T  .
Row 1:  #  #  .  !  .
Row 2:  .  .  .  .  .
Row 3:  .  !  #  #  .
Row 4:  .  .  .  .  G
```

<sub><code>max_steps = 200</code> · Terminal Goal <code>V(G) = 0</code></sub>
    </td>
    <td width="66%">

| Cell | Type | Cost / Reward | Rule |
| :---: | :--- | :---: | :--- |
| `S` | Start | `0 / 0` | Initial state `(0, 0)` |
| `.` | Normal | `1 / -1` | Standard move |
| `T` | Traffic | `5 / -5` | High-cost congestion |
| `!` | Hazard | `20 / -20` | **Charged once on entry only** |
| `#` | Obstacle | Blocked | Stay in place (`-1` step) |
| `G` | Goal | `1 / +100` | Terminal; keeps Manhattan admissible |

    </td>
  </tr>
</table>

---

## AI Paradigms

| Paradigm | Core Algorithms | Optional *(UI-Gated)* | Environment Knowledge | Execution Mode |
| :--- | :--- | :--- | :--- | :--- |
| **Classical Search** | `BFS`, `UCS`, `A* (Manhattan)` | `A* (Euclidean)` | Deterministic map & step costs | **Open-loop** (plans once; no replanning) |
| **Model-Based MDP** | `Value Iteration` | `Policy Iteration` | Full Transition Model $P(s' \mid s, a)$ | **Closed-loop** optimal policy $\pi^*(s)$ |
| **Model-Free RL** | `Q-Learning`, `SARSA` | — | **Interaction only** (no transition table) | **Closed-loop** learned $\epsilon$-greedy policy |

---

## Interactive Platform & Visuals

Launch `streamlit run app.py` to explore the **5-page Streamlit + Plotly platform** (Dark Navy / Light Neutral theme toggle, `Show Optional Algorithms` switch, strictly decoupled from `src/`):

- **01 Overview:** Research question, 3 paradigm cards, scenario-attributed KPIs synced to saved CSVs, and Key Findings.
- **02 Environment Lab:** Interactive 5×5 Gridworld with **Planned vs. Actual Trajectory**, live telemetry, and **Play / Step / Reset / Scrubber** controls.
- **03 Search Algorithms:** Side-by-side `BFS`, `UCS`, and `A*` comparison with explored-node overlays and step-count vs. path-cost analysis.
- **04 MDP & RL:** Separated **Value Heatmap + Policy Arrows** (MDP) and **Raw + 50-Ep Moving Average Learning Curves** (Q-Learning vs. SARSA).
- **05 Benchmark & Insights:** Separate Deterministic & Stochastic tabs, Mean ± Std tables, separated compute timings, and dynamic insights.

<table>
  <tr>
    <td width="50%" align="center">
      <img src="results/figures/path_visualization.png" alt="Search Comparison" width="100%" />
      <sub><strong>Classical Search:</strong> BFS, UCS, and A* paths &amp; node expansion</sub>
    </td>
    <td width="50%" align="center">
      <img src="results/figures/value_function_heatmap.png" alt="MDP Value Heatmap" width="100%" />
      <sub><strong>MDP Planning:</strong> Value function <code>V*(s)</code> &amp; greedy policy arrows</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="results/figures/rl_learning_curve.png" alt="RL Learning Curves" width="100%" />
      <sub><strong>Model-Free RL:</strong> Q-Learning vs. SARSA reward convergence</sub>
    </td>
    <td width="50%" align="center">
      <img src="results/figures/stochastic_benchmark_comparison.png" alt="Stochastic Benchmark" width="100%" />
      <sub><strong>Benchmark:</strong> Paradigm performance under <code>p_slip = 0.20</code></sub>
    </td>
  </tr>
</table>

---

## Experimental Results

Generated directly from `python -m src.evaluate` (`results/tables/`). Planning, Training, and Evaluation times are measured separately.

### Stochastic Benchmark (`p_slip = 0.20`, 200 Rollouts, Seeds `1000–1199`)

| Algorithm | Success | Avg Reward | Avg Cost | Avg Steps | Hazards | Plan / Train Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BFS** *(open-loop)* | `16.5%` | `-1.86 ± 43.27` | `18.52 ± 11.79` | `8.00 ± 0.00` | `0.475` | `0.130 ms` *(Plan)* |
| **UCS** *(open-loop)* | `16.5%` | `-1.86 ± 43.27` | `18.52 ± 11.79` | `8.00 ± 0.00` | `0.475` | `0.100 ms` *(Plan)* |
| **A\* (Manhattan)** *(open-loop)* | `16.5%` | `-1.86 ± 43.27` | `18.52 ± 11.79` | `8.00 ± 0.00` | `0.475` | `0.064 ms` *(Plan)* |
| **Value Iteration** | **`100.0%`** | **`84.99 ± 11.60`** | **`16.01 ± 11.60`** | `10.61 ± 2.34` | **`0.255`** | `11.146 ms` *(Plan)* |
| **Q-Learning** *(seed 42)* | **`100.0%`** | `84.73 ± 12.22` | `16.27 ± 12.22` | `10.61 ± 2.34` | **`0.255`** | `1,284.710 ms` *(Train)* |
| **SARSA** *(seed 42)* | **`100.0%`** | **`84.99 ± 11.60`** | **`16.01 ± 11.60`** | `10.61 ± 2.34` | **`0.255`** | `1,477.275 ms` *(Train)* |

> [!NOTE]
> **Analytical Validation:** For an 8-step open-loop plan under `p_slip = 0.20`, the exact zero-slip probability is $0.8^8 \approx 16.78\%$, matching the empirical **`16.5%`** (33 / 200 rollouts).

### Multi-Seed RL Robustness (5 Seeds: `42–46`, `p_slip = 0.20`)

| Algorithm | Mean Success | Mean Reward (Across Seeds) | Mean Hazards | Mean Train Time |
| :--- | :---: | :---: | :---: | :---: |
| **Q-Learning** | **`100.0%`** | `84.25 ± 1.22` | `0.254` | `1,197.2 ms` |
| **SARSA** | **`100.0%`** | **`84.89 ± 0.13`** | `0.255` | `1,366.7 ms` |

<details>
<summary><strong>View Deterministic Benchmark &amp; Detailed Compute Metrics (Optional Algorithms Included)</strong></summary>

#### Deterministic Benchmark (`p_slip = 0.00`, 1 Rollout)
All 8 algorithms reach the exact optimal path (**`100.0%` Success · `93.0` Reward · `8.0` Cost · `8.0` Steps · `0.0` Hazards**):

| Algorithm | Effort Metric | Planning Time | Training Time | Eval Time |
| :--- | :--- | :---: | :---: | :---: |
| **BFS** | `20` Expanded Nodes | `0.130 ms` | — | `0.494 ms` |
| **UCS** | `16` Expanded Nodes | `0.100 ms` | — | `0.459 ms` |
| **A\* (Manhattan)** | `9` Expanded Nodes | `0.064 ms` | — | `0.416 ms` |
| **A\* (Euclidean)** *(optional)* | `9` Expanded Nodes | `0.061 ms` | — | `0.244 ms` |
| **Value Iteration** | `9` iters / `180` updates | `2.962 ms` | — | `0.240 ms` |
| **Policy Iteration** *(optional)* | `8` iters / `2,100` updates | `9.238 ms` | — | `0.673 ms` |
| **Q-Learning** | `2,000` episodes | — | `1,299.103 ms` | `0.244 ms` |
| **SARSA** | `2,000` episodes | — | `1,209.213 ms` | `0.237 ms` |

#### Stochastic Compute Breakdown (`p_slip = 0.20`, 200 Rollouts)
- **A\* (Euclidean)** *(optional)*: `16.5%` success, `9` nodes, `0.061 ms` Plan, `33.825 ms` Eval.
- **Policy Iteration** *(optional)*: `100.0%` success (`84.99 ± 11.60` reward), `6` iters / `6,640` updates, `30.966 ms` Plan, `43.263 ms` Eval.
- **Value Iteration:** `28` iters / `560` updates, `11.146 ms` Plan, `43.314 ms` Eval.
- **Evaluation Times (200 rollouts):** Search `33.8–40.3 ms` · MDP `43.3 ms` · RL `42.6–43.0 ms`.

</details>

**Key Findings:**
- `A* (Manhattan)` dominates deterministic planning (`9` nodes in `0.064 ms`), cutting node expansions by `55%` vs. `BFS`.
- Open-loop Search collapses under `p_slip = 0.20` (`16.5%` success, `0.475` hazards), whereas closed-loop MDP & RL achieve `100.0%` success and cut hazards nearly in half (`0.255`).
- `Value Iteration` plans in `11.15 ms` using the known model, while `Q-Learning` and `SARSA` match its policy quality without any model after `~1.2–1.5 s` of interaction, with `SARSA` showing tighter multi-seed stability (`± 0.13` vs. `± 1.22`).

---

## Quickstart

```bash
git clone [https://github.com/el-sayedsamir/smart-delivery-agent-ai.git](https://github.com/el-sayedsamir/smart-delivery-agent-ai.git)
cd smart-delivery-agent-ai
python -m venv .venv && .venv\Scripts\Activate.ps1   # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

pytest -q                    # Run 24 unit & invariant tests
python -m src.evaluate       # Reproduce all CSV benchmarks & 300-DPI figures
python -m src.generate_gif   # Regenerate simulation GIF
streamlit run app.py         # Launch 5-page interactive platform
```

---

## Architecture

```mermaid
flowchart TD
    ENV["Gridworld Environment (src/environment.py)"]
    ENV --> SEARCH["Classical Search (src/search.py)"]
    ENV --> MDP["MDP Planning (src/mdp.py)"]
    ENV --> RL["Model-Free RL (src/rl.py)"]
    SEARCH & MDP & RL --> EVAL["Evaluation Engine (src/evaluate.py)"]
    SEARCH & MDP --> GIF["GIF Generator (src/generate_gif.py)"]
    EVAL & GIF --> RES["Saved Tables & Figures (results/)"]
    RES & ENV --> UI["5-Page Streamlit Platform (app.py)"]
```

<details>
<summary><strong>Repository Structure &amp; Test Suite (24 / 24 Passing)</strong></summary>

```text
smart-delivery-agent-ai/
├── .github/workflows/ci.yml    # Automated pytest CI on push & PR
├── app.py                      # 5-page Streamlit + Plotly dashboard
├── src/
│   ├── environment.py          # 5x5 Gridworld, slip dynamics & reward rules
│   ├── search.py               # BFS, UCS, A* (Manhattan & optional Euclidean)
│   ├── mdp.py                  # Value Iteration & optional Policy Iteration
│   ├── rl.py                   # Tabular Q-Learning & SARSA
│   ├── evaluate.py             # Reproducible benchmarks & 300-DPI charts
│   └── generate_gif.py         # Side-by-side simulation GIF
├── tests/                      # 24 pytest tests (env: 7, search: 6, mdp: 6, rl: 5)
├── results/                    # raw/, tables/, figures/
├── pytest.ini                  # Pytest discovery config
├── requirements.txt            # Dependencies
└── LICENSE                     # MIT License
```

</details>

---

## Scope & Roadmap

| Current Limitations | Planned Future Work *(Not Yet Implemented)* |
| :--- | :--- |
| Fixed tabular 5×5 state space (25 discrete states) | Deep Q-Network (`DQN`) for larger, procedural maps |
| Classical Search evaluated strictly open-loop | Online replanning `A*` baseline to compare replan latency |
| Static local CSV outputs | One-click experiment bundle export (CSV + JSON) from UI |

---

<div align="center">

**El-Sayed Samir Farag** · Artificial Intelligence Course Project · Tanta University

<a href="https://github.com/el-sayedsamir/smart-delivery-agent-ai"><img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub Repository" /></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-0D9488?style=for-the-badge" alt="MIT License" /></a>

</div>