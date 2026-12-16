<div align="center">

# Smart Delivery Agent AI
### A Comparative Study of Classical Search, MDP Planning, and Reinforcement Learning

<p>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=plotly&logoColor=white" alt="Matplotlib" />
  <img src="https://img.shields.io/badge/Tests-22%2F22%20Passing-2EA44F?style=for-the-badge&logo=pytest&logoColor=white" alt="Tests" />
  <img src="https://img.shields.io/badge/Benchmark-Reproducible-7C3AED?style=for-the-badge" alt="Reproducible" />
</p>

<p>
  <a href="#-live-stochastic-simulation">Live Simulation</a> •
  <a href="#-benchmark-results">Results</a> •
  <a href="#-visual-analysis">Visuals</a> •
  <a href="#-system-architecture">Architecture</a> •
  <a href="#-quickstart--reproducibility">Quickstart</a>
</p>

<br />

<img src="results/figures/agent_simulation.gif" alt="Live Stochastic Simulation: Open-Loop A* vs Closed-Loop MDP" width="92%" />

<p><em>Side-by-side stochastic rollout (<code>p_slip = 0.20</code>): Open-Loop A* slips off course, while Closed-Loop MDP Value Iteration recovers and reaches the customer.</em></p>

</div>

---

## Executive Snapshot

| Stochastic Success (MDP / RL) | Stochastic Success (Open-Loop Search) | A\* Deterministic Efficiency | Automated Test Suite |
| :---: | :---: | :---: | :---: |
| **`100.0%`**<br>*(200 / 200 rollouts)* | **`16.5%`**<br>*(Theory: $0.8^8 \approx 16.78\%$)* | **`9 Nodes`**<br>*(`0.039 ms` planning)* | **`22 / 22 Passed`**<br>*(`pytest -q`)* |

> [!IMPORTANT]
> **Central Research Question:** *When does each AI decision-making paradigm work well, and where do its limitations become visible?*

| AI Paradigm | Algorithms | What the Agent Knows / Uses | What It Demonstrates |
| :--- | :--- | :--- | :--- |
| **Classical Search** | `BFS`, `UCS`, `A*` | Known deterministic map and positive edge costs | Informed, cost-optimal pathfinding in deterministic worlds |
| **MDP Planning** | `Value Iteration` | Known transition model $P(s' \mid s, a)$ and rewards $R(s, s')$ | Risk-aware, closed-loop optimal planning under uncertainty |
| **Reinforcement Learning** | `Q-Learning`, `SARSA` | Environment interaction only (`reset` / `step`); **no transition table** | Model-free policy learning via trial-and-error exploration |

---

## System Architecture

```mermaid
flowchart LR
    ENV["<b>DeliveryEnv (5x5 Gridworld)</b><br/>States • Costs • Rewards<br/>Transition Model P(s'|s,a)"]
    SEARCH["<b>Classical Search</b><br/>BFS • UCS • A* (Manhattan)"]
    MDP["<b>MDP Planning</b><br/>Synchronous Value Iteration"]
    RL["<b>Reinforcement Learning</b><br/>Q-Learning • SARSA (Model-Free)"]
    EVAL["<b>Benchmark Engine</b><br/>Fixed Seeds • 200 Rollouts<br/>Separate Timings & Metrics"]
    OUT["<b>Artifacts & Reports</b><br/>Raw CSVs • Summary Tables<br/>300 DPI Plots • Simulation GIF"]

    ENV --> SEARCH
    ENV --> MDP
    ENV -. "reset() / step() only" .-> RL
    SEARCH --> EVAL
    MDP --> EVAL
    RL --> EVAL
    EVAL --> OUT
```

---

## Environment Design & Formal Rules

Implemented as the single source of truth in `src/environment.py`, the fixed **5×5 Delivery Gridworld** includes a short risky corridor beside Hazard cells alongside longer safer alternatives:

<table>
<tr>
<td width="42%" valign="top">

```text
Col:   0   1   2   3   4
Row 0: S   .   .   T   .
Row 1: #   #   .   !   .
Row 2: .   .   .   .   .
Row 3: .   !   #   #   .
Row 4: .   .   .   .   G
```

* **Actions:** `UP`, `DOWN`, `LEFT`, `RIGHT`
* **Deterministic:** `p_slip = 0.00`
* **Stochastic:** `p_slip = 0.20` (`0.80` intended, `0.10` each perpendicular slip)
* **Truncation:** `max_steps = 200` (no bootstrap on terminal/truncated steps)

</td>
<td width="58%" valign="top">

| Cell | Symbol | Search Cost | MDP/RL Reward | Rule |
| :--- | :---: | :---: | :---: | :--- |
| **Normal** | `.` | `1.0` | `-1.0` | Standard road |
| **Traffic** | `T` | `5.0` | `-5.0` | Congested road |
| **Hazard** | `!` | `20.0` | `-20.0` | Penalized **once on entry only**; stay-in-place gets `-1.0` |
| **Obstacle** | `#` | Blocked | Blocked | Collision stays in current cell (`-1.0`) |
| **Goal** | `G` | `1.0` | `+100.0` | Terminal state (`V(Goal) = 0`) |
| **Start** | `S` | `0.0` | `0.0` | No init cost/reward |

</td>
</tr>
</table>

<details>
<summary><b>Click to expand: Mathematical Formulations & Hyperparameters</b></summary>
<br />

* **A\* Admissible Heuristic (`src/search.py`):**
  $$h(s) = |r_s - r_g| + |c_s - c_g|$$
  Strictly admissible ($h(s) \le h^*(s)$) since the minimum traversable step cost is `1.0` (exhaustively verified in `tests/test_search.py`).
* **Synchronous Value Iteration (`src/mdp.py`):** $\gamma = 0.90$, $\theta = 10^{-4}$, $V(\text{Goal}) = 0$:
  $$V_{k+1}(s) = \max_{a \in \mathcal{A}} \sum_{s'} P(s' \mid s, a) \left[ R(s, s') + \gamma V_k(s') \right]$$
* **Q-Learning & SARSA (`src/rl.py`):** $\alpha = 0.10$, $\gamma = 0.90$, `2,000` episodes, `seed = 42`, exponential $\epsilon$-decay (`1.0 → 0.05`), evaluated greedily at $\epsilon = 0.0$:
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right] \quad \text{(Q-Learning)}$$
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma Q(s', a') - Q(s, a) \right] \quad \text{(SARSA)}$$

</details>

---

## Benchmark Results

> [!NOTE]
> **Fairness Protocol:** Search is evaluated **open-loop** in stochastic mode (plans once, executes without replanning). `Planning Time`, `Training Time`, and `Evaluation Time` are reported separately; `Expanded Nodes` and `MDP State Updates` are never conflated.

### Stochastic Scenario (`p_slip = 0.20`, 200 seeded rollouts, seeds `1000–1199`)

| Algorithm | Success Rate | Avg Reward (± SD) | Avg Cost (± SD) | Avg Steps (± SD) | Hazard Entries | Compute Metric | Plan / Train Time | Eval Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **BFS** *(open-loop)* | `16.5%` | `-1.86 ± 43.27` | `18.52 ± 11.79` | `8.00 ± 0.00` | `0.475` | `20` Expanded Nodes | `0.080 ms` *(Plan)* | `53.86 ms` |
| **UCS** *(open-loop)* | `16.5%` | `-1.86 ± 43.27` | `18.52 ± 11.79` | `8.00 ± 0.00` | `0.475` | `16` Expanded Nodes | `0.065 ms` *(Plan)* | `39.92 ms` |
| **A\*** *(open-loop)* | `16.5%` | `-1.86 ± 43.27` | `18.52 ± 11.79` | `8.00 ± 0.00` | `0.475` | `9` Expanded Nodes | `0.039 ms` *(Plan)* | `36.12 ms` |
| **Value Iteration** | **`100.0%`** | **`84.99 ± 11.60`** | `16.01 ± 11.60` | `10.61 ± 2.34` | **`0.255`** | `28` iters / `560` updates | `6.606 ms` *(Plan)* | `45.73 ms` |
| **Q-Learning** | **`100.0%`** | `84.73 ± 12.22` | `16.27 ± 12.22` | `10.61 ± 2.34` | **`0.255`** | `2,000` episodes | `1257.16 ms` *(Train)* | `45.39 ms` |
| **SARSA** | **`100.0%`** | **`84.99 ± 11.60`** | `16.01 ± 11.60` | `10.61 ± 2.34` | **`0.255`** | `2,000` episodes | `1364.95 ms` *(Train)* | `45.03 ms` |

<details>
<summary><b>Click to expand: Deterministic Scenario Table (<code>p_slip = 0.00</code>, 1 exact rollout)</b></summary>
<br />

| Algorithm | Success Rate | Avg Reward | Avg Cost | Avg Steps | Hazard Entries | Compute Metric | Plan / Train Time | Eval Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **BFS** | `100.0%` | `93.00` | `8.00` | `8.00` | `0.000` | `20` Expanded Nodes | `0.080 ms` *(Plan)* | `0.222 ms` |
| **UCS** | `100.0%` | `93.00` | `8.00` | `8.00` | `0.000` | `16` Expanded Nodes | `0.065 ms` *(Plan)* | `0.286 ms` |
| **A\*** | `100.0%` | `93.00` | `8.00` | `8.00` | `0.000` | **`9` Expanded Nodes** | **`0.039 ms`** *(Plan)* | `0.244 ms` |
| **Value Iteration** | `100.0%` | `93.00` | `8.00` | `8.00` | `0.000` | `9` iters / `180` updates | `1.764 ms` *(Plan)* | `0.250 ms` |
| **Q-Learning** | `100.0%` | `93.00` | `8.00` | `8.00` | `0.000` | `2,000` episodes | `1095.80 ms` *(Train)* | `0.241 ms` |
| **SARSA** | `100.0%` | `93.00` | `8.00` | `8.00` | `0.000` | `2,000` episodes | `1226.81 ms` *(Train)* | `0.237 ms` |

</details>

---

## Visual Analysis

<table>
  <tr>
    <td width="50%" align="center">
      <b>Deterministic Planned Paths</b><br/>
      <img src="results/figures/path_visualization.png" alt="Deterministic Paths" width="100%" />
    </td>
    <td width="50%" align="center">
      <b>MDP Value Function & Policy Arrows</b><br/>
      <img src="results/figures/value_function_heatmap.png" alt="MDP Value Heatmap" width="100%" />
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <b>RL Learning Curves (Q-Learning vs. SARSA)</b><br/>
      <img src="results/figures/rl_learning_curve.png" alt="RL Learning Curves" width="100%" />
    </td>
    <td width="50%" align="center">
      <b>Stochastic Benchmark Comparison (200 Rollouts)</b><br/>
      <img src="results/figures/stochastic_benchmark_comparison.png" alt="Stochastic Comparison" width="100%" />
    </td>
  </tr>
</table>

---

## Key Findings & Limitations

> [!TIP]
> **Analytical Validation:** Under `p_slip = 0.20`, an 8-step open-loop plan succeeds without slipping with probability $0.8^8 \approx 16.78\%$. Our 200-rollout benchmark measured **`16.5%`**, confirming exact alignment between theory and simulation.

* **Deterministic Efficiency:** `A*` finds the exact optimal cost (`8.0`) in only **9 node expansions** (`0.039 ms`) — cutting expansions by 55% vs. `BFS` (`20`) and 44% vs. `UCS` (`16`).
* **Robustness Under Uncertainty:** Closed-loop **Value Iteration**, **Q-Learning**, and **SARSA** restore **100% reliability**, raise average reward from `-1.86` to **`84.73–84.99`**, and nearly halve hazard entries (`0.255` vs. `0.475`).
* **Model-Based vs. Model-Free Trade-Off:** `Value Iteration` solves the stochastic MDP in `6.61 ms` given $P(s' \mid s, a)$. `Q-Learning` and `SARSA` match that performance without a transition model, requiring `~1.26–1.36 s` (`2,000` episodes) of experience.
* **Limitations:** Results reflect a compact 5×5 map, fixed reward/cost weights, open-loop Search execution, and a single RL training seed (`seed = 42`).

---

## Quickstart & Reproducibility

```bash
# 1. Clone the repository
git clone [https://github.com/el-sayedsamir/smart-delivery-agent-ai.git](https://github.com/el-sayedsamir/smart-delivery-agent-ai.git)
cd smart-delivery-agent-ai

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run all 22 automated unit tests
pytest -q

# 4. Reproduce all raw rollouts, summary tables, and 300 DPI figures
python -m src.evaluate

# 5. Regenerate the live stochastic simulation GIF
python -m src.generate_gif
```

<div align="center">
  <sub>Built by <b>El-Sayed Samir Farag</b> • Artificial Intelligence Course Project</sub>
</div>