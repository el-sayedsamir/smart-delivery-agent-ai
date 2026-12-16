<div align="center">

# Smart Delivery Agent AI
### A Comparative Study of Classical Search, MDP Planning, and Reinforcement Learning

<p>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=plotly&logoColor=white" alt="Matplotlib" />
  <img src="https://img.shields.io/badge/Tests-24%2F24%20Passing-2EA44F?style=for-the-badge&logo=pytest&logoColor=white" alt="Tests" />
  <img src="https://img.shields.io/badge/Algorithms-8%20Benchmarked-7C3AED?style=for-the-badge" alt="Algorithms" />
</p>

<p>
  <a href="#executive-snapshot">Overview</a> •
  <a href="#system-architecture">Architecture</a> •
  <a href="#environment-design--formal-rules">Environment</a> •
  <a href="#benchmark-results">Results</a> •
  <a href="#visual-analysis">Visuals</a> •
  <a href="#key-findings--limitations">Findings</a> •
  <a href="#quickstart--reproducibility">Quickstart</a>
</p>

<br />

<img src="results/figures/agent_simulation.gif" alt="Live Stochastic Simulation: Open-Loop A* vs Closed-Loop MDP" width="92%" />

<p><em>Side-by-side stochastic rollout (<code>p_slip = 0.20</code>): Open-Loop A* slips off course, while Closed-Loop MDP Value Iteration recovers and reaches the customer.</em></p>

</div>

---

## Executive Snapshot

| Stochastic Success (MDP / RL) | Stochastic Success (Open-Loop Search) | Policy vs. Value Iteration | Multi-Seed RL Stability (5 Seeds) | Automated Tests |
| :---: | :---: | :---: | :---: | :---: |
| **`100.0%`**<br>*(200 / 200 rollouts)* | **`16.5%`**<br>*(Theory: $0.8^8 \approx 16.78\%$)* | **`6` vs `28` Iters**<br>*(Identical `84.99` return)* | **`84.89 ± 0.13`**<br>*(SARSA across seeds 42–46)* | **`24 / 24`**<br>*(`pytest -q`)* |

> [!IMPORTANT]
> **Central Research Question:** *When does each AI decision-making paradigm work well, and where do its limitations become visible?*

| AI Paradigm | Algorithms Implemented | What the Agent Knows / Uses | What It Demonstrates |
| :--- | :--- | :--- | :--- |
| **Classical Search** | `BFS`, `UCS`, `A* (Manhattan)`, `A* (Euclidean)` | Known deterministic map and positive edge costs | Informed, cost-optimal pathfinding & heuristic admissibility |
| **MDP Planning** | `Value Iteration`, `Policy Iteration` | Known transition model $P(s' \mid s, a)$ and rewards $R(s, s')$ | Risk-aware, closed-loop optimal planning under uncertainty |
| **Reinforcement Learning** | `Q-Learning`, `SARSA` | Environment interaction only (`reset` / `step`); **no transition table** | Model-free policy learning & multi-seed stability |

---

## System Architecture

```mermaid
flowchart LR
    ENV["<b>DeliveryEnv (5x5 Gridworld)</b><br/>States • Costs • Rewards<br/>Transition Model P(s'|s,a)"]
    SEARCH["<b>Classical Search</b><br/>BFS • UCS • A* (Man / Euc)"]
    MDP["<b>MDP Planning</b><br/>Value Iteration • Policy Iteration"]
    RL["<b>Reinforcement Learning</b><br/>Q-Learning • SARSA (Model-Free)"]
    EVAL["<b>Benchmark Engine</b><br/>200 Rollouts • 5 RL Seeds<br/>Separate Timings & Metrics"]
    OUT["<b>Artifacts & Visuals</b><br/>Raw CSVs • Summary Tables<br/>300 DPI Plots • Simulation GIF"]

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
* **Truncation:** `max_steps = 200` (no bootstrap on terminal/truncated transitions)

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

* **A\* Admissible Heuristics (`src/search.py`):**
  $$h_{\text{Manhattan}}(s) = |r_s - r_g| + |c_s - c_g|, \qquad h_{\text{Euclidean}}(s) = \sqrt{(r_s - r_g)^2 + (c_s - c_g)^2}$$
  Both satisfy $h_{\text{Euclidean}}(s) \le h_{\text{Manhattan}}(s) \le h^*(s)$ for every traversable state (exhaustively verified in `tests/test_search.py`).
* **MDP Planning (`src/mdp.py`):** $\gamma = 0.90$, $\theta = 10^{-4}$, $V(\text{Goal}) = 0$:
  * *Synchronous Value Iteration:* $V_{k+1}(s) = \max_{a \in \mathcal{A}} \sum_{s'} P(s' \mid s, a) [ R(s, s') + \gamma V_k(s') ]$
  * *Policy Iteration:* Alternates iterative policy evaluation to $\theta = 10^{-4}$ with greedy policy improvement until $\pi_{k+1} = \pi_k$.
* **Model-Free RL (`src/rl.py`):** $\alpha = 0.10$, $\gamma = 0.90$, `2,000` episodes, exponential $\epsilon$-decay (`1.0 → 0.05`), evaluated greedily at $\epsilon = 0.0$:
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right] \quad \text{(Q-Learning)}$$
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma Q(s', a') - Q(s, a) \right] \quad \text{(SARSA)}$$

</details>

---

## Benchmark Results

> [!NOTE]
> **Fairness Protocol:** Search is evaluated **open-loop** in stochastic mode (plans once, executes without replanning). `Planning Time`, `Training Time`, and `Evaluation Time` are measured separately; `Expanded Nodes` and `MDP State Updates` are never conflated.

### Stochastic Scenario (`p_slip = 0.20`, 200 seeded rollouts, seeds `1000–1199`)

| Algorithm | Success Rate | Avg Reward (± SD) | Avg Cost (± SD) | Avg Steps (± SD) | Hazard Entries | Compute Metric | Plan / Train Time | Eval Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **BFS** *(open-loop)* | `16.5%` | `-1.86 ± 43.27` | `18.52 ± 11.79` | `8.00 ± 0.00` | `0.475` | `20` Expanded Nodes | `0.130 ms` *(Plan)* | `40.30 ms` |
| **UCS** *(open-loop)* | `16.5%` | `-1.86 ± 43.27` | `18.52 ± 11.79` | `8.00 ± 0.00` | `0.475` | `16` Expanded Nodes | `0.100 ms` *(Plan)* | `33.83 ms` |
| **A\* (Manhattan)** *(open-loop)* | `16.5%` | `-1.86 ± 43.27` | `18.52 ± 11.79` | `8.00 ± 0.00` | `0.475` | **`9` Expanded Nodes** | `0.064 ms` *(Plan)* | `34.02 ms` |
| **A\* (Euclidean)** *(open-loop)* | `16.5%` | `-1.86 ± 43.27` | `18.52 ± 11.79` | `8.00 ± 0.00` | `0.475` | **`9` Expanded Nodes** | `0.061 ms` *(Plan)* | `33.83 ms` |
| **Value Iteration** | **`100.0%`** | **`84.99 ± 11.60`** | `16.01 ± 11.60` | `10.61 ± 2.34` | **`0.255`** | `28` iters / `560` updates | `11.15 ms` *(Plan)* | `43.31 ms` |
| **Policy Iteration** | **`100.0%`** | **`84.99 ± 11.60`** | `16.01 ± 11.60` | `10.61 ± 2.34` | **`0.255`** | **`6` iters** / `6,640` updates | `30.97 ms` *(Plan)* | `43.26 ms` |
| **Q-Learning** *(seed 42)* | **`100.0%`** | `84.73 ± 12.22` | `16.27 ± 12.22` | `10.61 ± 2.34` | **`0.255`** | `2,000` episodes | `1284.71 ms` *(Train)* | `42.60 ms` |
| **SARSA** *(seed 42)* | **`100.0%`** | **`84.99 ± 11.60`** | `16.01 ± 11.60` | `10.61 ± 2.34` | **`0.255`** | `2,000` episodes | `1477.28 ms` *(Train)* | `42.96 ms` |

### Multi-Seed RL Robustness (`p_slip = 0.20`, 5 Training Seeds: `42, 43, 44, 45, 46`)

| Algorithm | Training Seeds | Mean Success Rate | Mean Reward | Reward Std Across Seeds | Mean Hazard Entries | Mean Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Q-Learning** | `[42, 43, 44, 45, 46]` | **`100.0%`** | `84.25` | `± 1.22` | `0.254` | `1197.2 ms` |
| **SARSA** | `[42, 43, 44, 45, 46]` | **`100.0%`** | **`84.89`** | **`± 0.13`** | `0.255` | `1366.7 ms` |

<details>
<summary><b>Click to expand: Deterministic Scenario Table (<code>p_slip = 0.00</code>, 1 exact rollout)</b></summary>
<br />

| Algorithm | Success Rate | Avg Reward | Avg Cost | Avg Steps | Hazard Entries | Compute Metric | Plan / Train Time | Eval Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **BFS** | `100.0%` | `93.00` | `8.00` | `8.00` | `0.000` | `20` Expanded Nodes | `0.130 ms` *(Plan)* | `0.494 ms` |
| **UCS** | `100.0%` | `93.00` | `8.00` | `8.00` | `0.000` | `16` Expanded Nodes | `0.100 ms` *(Plan)* | `0.459 ms` |
| **A\* (Manhattan)** | `100.0%` | `93.00` | `8.00` | `8.00` | `0.000` | **`9` Expanded Nodes** | `0.064 ms` *(Plan)* | `0.416 ms` |
| **A\* (Euclidean)** | `100.0%` | `93.00` | `8.00` | `8.00` | `0.000` | **`9` Expanded Nodes** | `0.061 ms` *(Plan)* | `0.244 ms` |
| **Value Iteration** | `100.0%` | `93.00` | `8.00` | `8.00` | `0.000` | `9` iters / `180` updates | `2.962 ms` *(Plan)* | `0.240 ms` |
| **Policy Iteration** | `100.0%` | `93.00` | `8.00` | `8.00` | `0.000` | `8` iters / `2,100` updates | `9.238 ms` *(Plan)* | `0.673 ms` |
| **Q-Learning** | `100.0%` | `93.00` | `8.00` | `8.00` | `0.000` | `2,000` episodes | `1299.10 ms` *(Train)* | `0.244 ms` |
| **SARSA** | `100.0%` | `93.00` | `8.00` | `8.00` | `0.000` | `2,000` episodes | `1209.21 ms` *(Train)* | `0.237 ms` |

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

* **Deterministic Efficiency:** Both `A* (Manhattan)` and `A* (Euclidean)` reach the exact optimal cost (`8.0`) in only **9 node expansions** (`~0.06 ms`), cutting expansions by 55% vs. `BFS` (`20`) and 44% vs. `UCS` (`16`).
* **Value Iteration vs. Policy Iteration:** Both converge to the identical optimal stochastic policy (`84.99 ± 11.60`). `Policy Iteration` converges in nearly **5× fewer outer iterations** (`6` vs. `28`), whereas `Value Iteration` requires far fewer total state-value backups (`560` vs. `6,640`) and lower wall-clock planning time (`11.15 ms` vs. `30.97 ms`).
* **Multi-Seed RL Stability:** Across 5 independent training seeds (`42–46`), both RL agents achieve **100% success** without ever seeing $P(s' \mid s, a)$, with **SARSA** delivering higher mean reward (`84.89` vs. `84.25`) and nearly **10× lower variance across seeds** (`± 0.13` vs. `± 1.22`).
* **Limitations:** Results are scoped to a compact 5×5 Gridworld (where Manhattan and Euclidean heuristics tie at `9` expansions), fixed reward/cost weights, and open-loop Search execution under uncertainty.

---

## Quickstart & Reproducibility

```bash
# 1. Clone the repository
git clone [https://github.com/el-sayedsamir/smart-delivery-agent-ai.git](https://github.com/el-sayedsamir/smart-delivery-agent-ai.git)
cd smart-delivery-agent-ai

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run all 24 automated unit tests
pytest -q

# 4. Reproduce all raw rollouts, summary tables, multi-seed RL stats, and 300 DPI figures
python -m src.evaluate

# 5. Regenerate the live stochastic simulation GIF
python -m src.generate_gif
```

<div align="center">
  <sub>Built by <b>El-Sayed Samir Farag</b> • Artificial Intelligence Course Project</sub>
</div>