# Smart Delivery Agent: A Comparative Study of Search, MDP Planning, and Reinforcement Learning

**A controlled, reproducible benchmark comparing Classical Graph Search (`BFS`, `UCS`, `A*`), Model-Based MDP Planning (`Value Iteration`), and Model-Free Reinforcement Learning (`Q-Learning`, `SARSA`) on a 5×5 city delivery Gridworld under deterministic and stochastic dynamics.**

---

## Table of Contents

1. [Project Overview & Research Question](#1-project-overview--research-question)
2. [Environment Design & Formal Rules](#2-environment-design--formal-rules)
3. [Algorithms & Mathematical Formulations](#3-algorithms--mathematical-formulations)
4. [Experimental Protocol & Fairness Standards](#4-experimental-protocol--fairness-standards)
5. [Benchmark Results](#5-benchmark-results)
6. [Visual Analysis](#6-visual-analysis)
7. [Key Findings & Limitations](#7-key-findings--limitations)
8. [Repository Architecture](#8-repository-architecture)
9. [Installation, Testing & Reproducibility](#9-installation-testing--reproducibility)

---

## 1. Project Overview & Research Question

Autonomous agents operating in real-world environments face a fundamental trade-off between **computational efficiency**, **model assumptions**, and **robustness under uncertainty**. This project builds a clean, modular Python simulation of a delivery robot navigating from a Warehouse (`S`) to a Customer (`G`) to answer one central question:

> **When does each AI decision-making paradigm work well, and where do its limitations become visible?**

| AI Paradigm | Algorithms Implemented | What the Agent Knows / Uses | What It Demonstrates |
| :--- | :--- | :--- | :--- |
| **Classical Search** | `BFS`, `UCS`, `A*` | Full deterministic map and positive edge costs | Informed, cost-optimal pathfinding in known deterministic environments |
| **MDP Planning** | `Value Iteration` | Known stochastic transition model $P(s' \mid s, a)$ and reward function $R(s, s')$ | Risk-aware, closed-loop optimal planning under action uncertainty |
| **Reinforcement Learning** | `Q-Learning`, `SARSA` | Environment interaction only (`reset` / `step`); **no transition table** | Model-free policy learning via trial-and-error and exploration |

---

## 2. Environment Design & Formal Rules

Implemented as the single source of truth in `src/environment.py`, the default **5×5 Delivery Gridworld** is deliberately designed with a **short, risky route** adjacent to Hazard cells and **longer, safer alternatives**, alongside Traffic and Obstacles:

```text
Col:   0   1   2   3   4
Row 0: S   .   .   T   .
Row 1: #   #   .   !   .
Row 2: .   .   .   .   .
Row 3: .   !   #   #   .
Row 4: .   .   .   .   G
```

### Cell Semantics (Centralized Costs & Rewards)

| Cell Type | Symbol | Search Cost (on entry) | MDP / RL Reward (on entry) | Behavioral Rule |
| :--- | :---: | :---: | :---: | :--- |
| **Normal Road** | `.` | `1.0` | `-1.0` | Standard traversable road |
| **Traffic Zone** | `T` | `5.0` | `-5.0` | Traversable but high-cost / congested |
| **Hazard** | `!` | `20.0` | `-20.0` | Heavily penalized **once upon entry only**; staying in place after a collision incurs `-1.0` |
| **Obstacle** | `#` | Impassable | Impassable | Collision leaves the agent in its current cell (`-1.0`) |
| **Goal** | `G` | `1.0` | `+100.0` | Terminal state (`V(Goal) = 0.0`); episode ends immediately |
| **Start** | `S` | `0.0` at init | `0.0` at init | No cost or reward charged at initialization |

### Transition & Termination Semantics
* **Action Space:** 4 discrete actions — `UP`, `DOWN`, `LEFT`, `RIGHT`.
* **Deterministic Mode (`p_slip = 0.0`):** Intended action succeeds with probability `1.0` (subject to wall/obstacle collisions).
* **Stochastic Mode (`p_slip = 0.20`):** Intended direction occurs with probability `0.80`; each perpendicular direction occurs with probability `0.10`. Duplicate outcomes (e.g., boundary + slip) are aggregated so $\sum_{s'} P(s' \mid s, a) = 1.0$.
* **Truncation Rule:** Episodes truncate at `max_steps = 200` if Goal is not reached; RL never bootstraps on terminal or truncated transitions.

---

## 3. Algorithms & Mathematical Formulations

### 3.1 Classical Graph Search (`src/search.py`)
* **BFS:** Explores level-by-level to minimize total moves (unweighted).
* **UCS:** Priority-queue search ordered by cumulative path cost $g(n)$, ignoring stale queue entries.
* **A\*:** Ordered by $f(n) = g(n) + h(n)$ using the **Manhattan distance** heuristic:
  $$h(s) = \vert{}r_s - r_g\vert{} + \vert{}c_s - c_g\vert{}$$
  Because the minimum traversable step cost is `1.0`, $h(s)$ is **strictly admissible** ($h(s) \le h^*(s)$ for all states, verified exhaustively in `tests/test_search.py`).

### 3.2 MDP Planning: Synchronous Value Iteration (`src/mdp.py`)
Computes the optimal value function $V^*(s)$ using synchronous Bellman optimality backups ($\gamma = 0.90$, convergence threshold $\theta = 10^{-4}$, $V(\text{Goal}) = 0$):

$$V_{k+1}(s) = \max_{a \in \mathcal{A}} \sum_{s'} P(s' \mid s, a) \left[ R(s, s') + \gamma V_k(s') \right]$$

Stops when $\max_s \vert{}V_{k+1}(s) - V_k(s)\vert{} < \theta$, then extracts a deterministic greedy policy $\pi^*(s)$ with consistent tie-breaking.

### 3.3 Model-Free Reinforcement Learning (`src/rl.py`)
Both agents learn strictly through `env.reset()` and `env.step(a)` with $\alpha = 0.10$, $\gamma = 0.90$, `2,000` episodes, `seed = 42`, and exponential $\epsilon$-greedy decay (`1.0 → 0.05`):

* **Q-Learning (Off-Policy TD Control):**
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$
* **SARSA (On-Policy TD Control):**
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma Q(s', a') - Q(s, a) \right]$$

After training, learned policies are evaluated strictly greedily ($\epsilon = 0.0$).

---

## 4. Experimental Protocol & Fairness Standards

* **Reproducibility:** All stochastic sampling uses explicit `numpy.random.Generator` instances with documented fixed seeds (`seed = 42` for RL training; `seeds 1000–1199` for 200 stochastic evaluation rollouts).
* **Open-Loop Search Assumption:** In the stochastic benchmark, Classical Search plans once on the deterministic map and executes its fixed action sequence without replanning. This explicitly exposes the limitation of open-loop planning under stochastic dynamics.
* **Strict Metric Separation:**
  * **Planning Time** (Search & MDP), **Training Time** (RL), and **Evaluation Time** (rollouts) are measured independently via `time.perf_counter()`.
  * **Expanded Nodes** (Search) and **MDP State Updates** (Value Iteration) are reported in separate columns and never equated.

---

## 5. Benchmark Results

### 5.1 Deterministic Scenario (`p_slip = 0.00`, 1 exact rollout)

| Algorithm | Success Rate | Avg Reward | Avg Cost | Avg Steps | Hazard Entries | Compute Metric | Plan / Train Time (ms) | Eval Time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **BFS** | `1.000` | `93.00` | `8.00` | `8.00` | `0.000` | `20` Expanded Nodes | `0.080` *(Plan)* | `0.222` |
| **UCS** | `1.000` | `93.00` | `8.00` | `8.00` | `0.000` | `16` Expanded Nodes | `0.065` *(Plan)* | `0.286` |
| **A\*** | `1.000` | `93.00` | `8.00` | `8.00` | `0.000` | `9` Expanded Nodes | `0.039` *(Plan)* | `0.244` |
| **Value Iteration** | `1.000` | `93.00` | `8.00` | `8.00` | `0.000` | `9` iters / `180` updates | `1.764` *(Plan)* | `0.250` |
| **Q-Learning** | `1.000` | `93.00` | `8.00` | `8.00` | `0.000` | `2,000` episodes | `1095.795` *(Train)* | `0.241` |
| **SARSA** | `1.000` | `93.00` | `8.00` | `8.00` | `0.000` | `2,000` episodes | `1226.807` *(Train)* | `0.237` |

### 5.2 Stochastic Scenario (`p_slip = 0.20`, 200 seeded rollouts, seeds `1000–1199`)

| Algorithm | Success Rate | Avg Reward (± SD) | Avg Cost (± SD) | Avg Steps (± SD) | Avg Hazard Entries | Compute Metric | Plan / Train Time (ms) | Eval Time (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **BFS** *(open-loop)* | `0.165` | `-1.86 ± 43.27` | `18.52 ± 11.79` | `8.00 ± 0.00` | `0.475` | `20` Expanded Nodes | `0.080` *(Plan)* | `53.864` |
| **UCS** *(open-loop)* | `0.165` | `-1.86 ± 43.27` | `18.52 ± 11.79` | `8.00 ± 0.00` | `0.475` | `16` Expanded Nodes | `0.065` *(Plan)* | `39.920` |
| **A\*** *(open-loop)* | `0.165` | `-1.86 ± 43.27` | `18.52 ± 11.79` | `8.00 ± 0.00` | `0.475` | `9` Expanded Nodes | `0.039` *(Plan)* | `36.121` |
| **Value Iteration** | `1.000` | `84.99 ± 11.60` | `16.01 ± 11.60` | `10.61 ± 2.34` | `0.255` | `28` iters / `560` updates | `6.606` *(Plan)* | `45.729` |
| **Q-Learning** | `1.000` | `84.73 ± 12.22` | `16.27 ± 12.22` | `10.61 ± 2.34` | `0.255` | `2,000` episodes | `1257.161` *(Train)* | `45.389` |
| **SARSA** | `1.000` | `84.99 ± 11.60` | `16.01 ± 11.60` | `10.61 ± 2.34` | `0.255` | `2,000` episodes | `1364.946` *(Train)* | `45.025` |

---

## 6. Visual Analysis

### Planned Paths (Deterministic Mode)
<img src="results/figures/path_visualization.png" alt="Deterministic Planned Paths" width="100%" />

### MDP Value Function & Optimal Policy Arrows (`p_slip = 0.00` vs. `p_slip = 0.20`)
<img src="results/figures/value_function_heatmap.png" alt="MDP Value Function Heatmap" width="100%" />

### Reinforcement Learning Training Curves (`Q-Learning` vs. `SARSA`)
<img src="results/figures/rl_learning_curve.png" alt="RL Learning Curves" width="100%" />

### Stochastic Benchmark Comparison (200 Rollouts)
<img src="results/figures/stochastic_benchmark_comparison.png" alt="Stochastic Benchmark Comparison" width="100%" />

---

## 7. Key Findings & Limitations

### Key Findings
1. **Search Dominates Deterministic Efficiency:** On the known deterministic map, all six algorithms achieve the exact optimal reward (`93.00`, cost `8.00`), but **A\*** expands only **9 nodes** in **0.039 ms** — a 55% reduction over `BFS` (`20` nodes) and 44% over `UCS` (`16` nodes), while avoiding the `>1,000 ms` training overhead of RL.
2. **Open-Loop Search Breaks Under Uncertainty:** With `p_slip = 0.20`, open-loop Search drops to a **16.5% success rate** and **`-1.86 ± 43.27`** average reward. This closely matches the analytical probability of completing 8 intended steps without slipping ($0.8^8 \approx 16.78\%$), confirming experimental correctness.
3. **Closed-Loop Policies Restore Reliability:** **Value Iteration**, **Q-Learning**, and **SARSA** all achieve **100% success**, raise average reward to **`84.73–84.99`**, and reduce hazard entries by nearly half (`0.255` vs. `0.475` per episode).
4. **Model-Based vs. Model-Free Trade-Off:** Given the transition model, `Value Iteration` computes the exact optimal policy in `6.61 ms` (`28` iterations). Without access to the transition table, `SARSA` matches the exact MDP return (`84.99 ± 11.60`) and `Q-Learning` reaches `84.73 ± 12.22` after `2,000` episodes (`~1.26–1.36 s`).

### Limitations
* Findings are scoped to a compact 5×5 Gridworld and a specific cost/reward structure (`+100` Goal, `-20` Hazard, `-5` Traffic).
* Search is evaluated strictly under the open-loop assumption in stochastic mode (closed-loop replanning with A\* would improve success rate at higher runtime cost).
* RL benchmarks use a single training seed (`seed = 42`) and fixed hyperparameters ($\alpha = 0.10, \gamma = 0.90$, exponential $\epsilon$-decay `1.0 → 0.05`); RL performance can vary across seeds and hyperparameter schedules.

---

## 8. Repository Architecture

```text
smart-delivery-agent-ai/
├── src/
│   ├── __init__.py
│   ├── environment.py      # Gridworld layout, transitions, costs, rewards, reset/step API
│   ├── search.py           # BFS, UCS, A* (Manhattan heuristic), and SearchResult metrics
│   ├── mdp.py              # Synchronous Value Iteration, greedy policy, text formatter
│   ├── rl.py               # Model-free Q-Learning & SARSA with training logs
│   └── evaluate.py         # Seeded benchmark runner, CSV/table exporter, Matplotlib plots
├── tests/
│   ├── test_environment.py # Transition probabilities, collisions, rewards, terminal/seed checks
│   ├── test_search.py      # Optimality (UCS == A*), BFS min-steps, Manhattan admissibility
│   ├── test_mdp.py         # Convergence, V(Goal)=0, policy completeness, reproducibility
│   └── test_rl.py          # Update math, no terminal bootstrap, epsilon decay, reproducibility
├── results/
│   ├── figures/            # Generated 300 DPI PNG visualizations
│   ├── tables/             # deterministic_summary.csv & stochastic_summary.csv
│   └── raw/                # Per-rollout CSV records & rl_training_logs.csv
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## 9. Installation, Testing & Reproducibility

```bash
# 1. Clone the repository
git clone [https://github.com/el-sayedsamir/smart-delivery-agent-ai.git](https://github.com/el-sayedsamir/smart-delivery-agent-ai.git)
cd smart-delivery-agent-ai

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the automated test suite (22 unit tests)
pytest -q

# 4. Reproduce all raw rollouts, summary tables, and 300 DPI figures
python -m src.evaluate
```