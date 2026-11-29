# Cross-Domain Reinforcement Learning for UAV-to-UGV Navigation

A Python robotics and reinforcement learning project investigating whether a policy learned by a simulated aerial vehicle can help train a ground vehicle. It combines **PPO, SAC, and TD3 experiments** in Gymnasium and Stable-Baselines3 with a tested foundation for reproducible navigation simulation.

The original experiments compare UGV agents trained from scratch against agents initialized with UAV policy weights. The recorded results show **no demonstrated transfer-learning advantage**. A separate modular UAV environment now supports randomized navigation tasks; no trained agents or learning-performance results are claimed for that new environment.

> **Portfolio scope: complete through Phase 2.2; further development paused.** The original experiments and results are preserved. The Phase 2.2 baseline includes **242 automated tests**, immutable scenarios, geometry validation, seeded generation, and `DroneNavigationEnv`. These are simplified planar simulations without runtime obstacle avoidance or real-world deployment validation.

| Completed work | Evidence |
|---|---|
| Original RL experiments | Nine training entry points: UAV, UGV baseline, and UGV transfer for PPO/SAC/TD3 |
| Transfer and evaluation pipeline | Strict policy-weight loading, recorded metrics, and existing comparison plots |
| Modular navigation foundation | Shared immutable scenarios, reproducible start/goal generation, bounded UAV observations, and tested episode rules |

## Recorded Results at a Glance

PPO and SAC baseline and transfer agents reached the goal in the recorded fixed scenario. Both TD3 agents exited the world bounds. These measurements cover **10 deterministic episodes per agent on the same task**, not independent scenarios or training seeds; they do not establish improved sample efficiency or generalization from transfer.

![Baseline vs. Transfer Average Reward — historical fixed-scenario evaluation](results/plots/baseline_vs_transfer_reward.png)

See the [full results and remaining plots](#historical-results), [recorded metrics](results/evaluation_results.csv), and [evaluation methodology](results/evaluation_summary.md).

## Quick Start

Use Python **3.12** and run commands from the repository root. Follow [Installation](#installation) to clone the repository and create and activate a virtual environment, then:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests/ -q
```

Try one reproducible UAV reset and step without training or saved model files:

```bash
python -c "from src.envs.navigation import DroneNavigationEnv; env = DroneNavigationEnv(); obs, info = env.reset(seed=42); print('Reset:', obs); obs, reward, terminated, truncated, info = env.step([0.0, 0.0]); print('Step:', info); env.close()"
```

The plots above are already saved in the repository. Historical training and model evaluation are optional workflows described below; they use the original environments.

---

## Overview

The original experiment has three stages:

1. Train PPO, SAC, and TD3 policies in the UAV environment.
2. Train baseline PPO, SAC, and TD3 policies from scratch in the UGV environment.
3. Initialize new UGV policies from UAV policy weights and continue training in the UGV environment.

The goal is to compare UGV baseline and transfer performance and study whether prior training provides a useful initialization. The recorded evaluation does not establish a meaningful transfer-learning advantage.

---

## Key Features

- Original custom Gymnasium UAV and UGV environments for the recorded experiments
- PPO, SAC, and TD3 training scripts using Stable-Baselines3
- UGV training from scratch and UAV-to-UGV policy-weight initialization
- Automated tests for environment behavior and policy-weight transfer
- Evaluation of reward, success rate, episode length, and out-of-bounds rate
- CSV-based result plotting and documented historical evaluation results
- Separate `DroneNavigationEnv` with seeded scenarios, configurable dynamics, bounded float32 observations, and explicit termination/truncation handling

---

## Original Experiment Environment Design

The original `DroneEnv` and `UGVEnv` expose six observation values: **X position, Y position, X velocity, Y velocity, goal X, and goal Y**. Each action has two continuous values in the range `[-1, 1]`.

### UAV Environment

**File:** `src/envs/drone_env.py`

The UAV is a simplified 2D point-mass model. Its two actions change X and Y acceleration, which updates velocity and position.

Velocity is clipped to a defined range. The agent receives a reward for reducing distance to the goal, with a small action penalty, a success bonus, and an out-of-bounds penalty.

### UGV Environment

**File:** `src/envs/ugv_env.py`

The UGV uses a similar 2D model with different acceleration and velocity limits.

Its actions are named `throttle` and `steer`, but they independently change X and Y velocity. The model does not currently simulate vehicle heading, wheel dynamics, or physical steering.

### Shared Environment Properties

In both environments:

- The agent starts at `(0, 0)`.
- The goal is fixed at `(8, 8)`.
- Episodes have a maximum of 200 steps.
- Episodes terminate when the agent reaches the goal or leaves the world boundary.
- There are currently no obstacles or randomized starting positions and goals.

These simplified environments were designed for initial comparisons between baseline and transfer-learning agents.

## Modular Navigation Foundation (Phase 2.1–2.2)

The separate [`src/envs/navigation/`](src/envs/navigation/) package preserves those experiment baselines while adding:

- Frozen `Scenario`, `CircleObstacle`, and `ScenarioConfig` data structures with explicit geometry and clearance rules.
- Reproducible start/goal generation using an explicit NumPy RNG and a bounded sampling budget.
- `DroneNavigationEnv`: planar X/Y acceleration controls, configurable timestep and speed limits, randomized or fixed-scenario resets, and finite six-value observations.

The scenario layer can describe fixed circular obstacles, but the UAV environment **rejects obstacle scenarios** until runtime collision handling exists. It has no sensors or rendering. The historical training scripts do not use it, and the saved evaluation results do not measure it.

See the [navigation architecture](docs/navigation_architecture.md) for equations, interfaces, and design decisions, and [project notes](docs/project_notes.md) for the experimental history. Heading-based UGV navigation remains outside this portfolio snapshot's completed scope.

---

## Algorithms and Transfer Method

| Algorithm | Learning Type | Role in Project |
|---|---|---|
| PPO | On-policy | Continuous-control baseline and transfer experiment |
| SAC | Off-policy | Entropy-regularized continuous-control baseline and transfer experiment |
| TD3 | Off-policy | Twin-critic continuous-control baseline and transfer experiment |

Transfer learning copies trained UAV **policy parameters** into a newly initialized UGV model of the same algorithm, then continues training in the UGV environment.

The implementation verifies parameter-name compatibility using strict weight loading.

This approach uses policy-weight initialization and fine-tuning. It does not transfer replay-buffer experience or demonstrate real-world sim-to-real transfer.

---

## Repository Structure

```text
rl-tl-drone-to-ugv/
├── README.md
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
│
├── src/
│   ├── envs/
│   │   ├── drone_env.py
│   │   ├── ugv_env.py
│   │   └── navigation/
│   │       ├── __init__.py
│   │       ├── scenarios.py
│   │       └── drone.py
│   │
│   ├── train/
│   │   ├── train_drone_ppo.py
│   │   ├── train_drone_sac.py
│   │   ├── train_drone_td3.py
│   │   ├── train_ugv_baseline.py
│   │   ├── train_ugv_sac.py
│   │   ├── train_ugv_td3.py
│   │   ├── train_ugv_transfer.py
│   │   ├── train_ugv_sac_transfer.py
│   │   └── train_ugv_td3_transfer.py
│   │
│   ├── models/
│   │   └── transfer_utils.py
│   │
│   └── eval/
│       ├── evaluate_agent.py
│       └── plot_results.py
│
├── tests/
│   ├── test_drone_env.py
│   ├── test_ugv_env.py
│   ├── test_transfer_utils.py
│   ├── test_scenarios.py
│   ├── test_scenario_generation.py
│   └── test_drone_navigation.py
│
├── results/
│   ├── evaluation_results.csv
│   ├── evaluation_summary.md
│   ├── raw_evaluation_output.txt
│   └── plots/
│       ├── average_reward_comparison.png
│       ├── baseline_vs_transfer_reward.png
│       └── success_rate_comparison.png
│
├── docs/
│   ├── project_notes.md
│   └── navigation_architecture.md
│
└── configs/
```

---

## Installation

Python **3.12.3 on Windows** was used for the documented development tests.

### 1. Clone the Repository

```bash
git clone https://github.com/alexvarg565/rl-tl-drone-to-ugv.git
cd rl-tl-drone-to-ugv
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

For regular use:

```bash
python -m pip install -r requirements.txt
```

For development and testing:

```bash
python -m pip install -r requirements-dev.txt
```

---

## Training Workflow

Run these commands from the repository root.

These entry points train the **original** fixed-scenario environments. They do not train `DroneNavigationEnv` or reproduce new modular-environment results.

Train the corresponding UAV model before running its UGV transfer script. Training saves model artifacts under `models/`.

### 1. UAV Training

Train PPO, SAC, and TD3 agents in the UAV navigation environment.

```bash
python -m src.train.train_drone_ppo
python -m src.train.train_drone_sac
python -m src.train.train_drone_td3
```

### 2. UGV Baseline Training

Train separate UGV agents from scratch to establish baseline performance.

```bash
python -m src.train.train_ugv_baseline
python -m src.train.train_ugv_sac
python -m src.train.train_ugv_td3
```

### 3. UAV-to-UGV Transfer Training

Initialize UGV agents using UAV-trained policy weights and continue training on the UGV environment.

```bash
python -m src.train.train_ugv_transfer
python -m src.train.train_ugv_sac_transfer
python -m src.train.train_ugv_td3_transfer
```

---

## Testing

The Phase 2.2 baseline includes tests for the original environments and transfer utilities, shared scenarios, and the new UAV environment.

Its **242 tests** comprise 19 original environment/transfer tests, 123 scenario tests, and 100 modular UAV tests. Later local drafts are outside this snapshot and may add tests to a working-tree run.

Tests cover:

- Environment reset behavior and observations
- Movement physics and action clipping
- Goal-reaching success conditions
- Boundary failures
- Episode truncation
- Policy-weight copying for PPO, SAC, and TD3
- Missing-model error handling
- Immutable scenario data, geometry validation, clearance edge cases, and seeded generation
- Modular UAV reset replay, configurable motion, finite terminal observations, and invalid-input handling

Run all tests using:

```bash
python -m pytest tests/ -v
```

These tests verify code behavior. They do not reproduce historical training runs or establish that transferred policies outperform baselines.

### Verified Development Environment

The tests were run using the following environment:

| Package | Tested Version |
|---|---|
| Python | 3.12.3 |
| Gymnasium | 1.2.3 |
| Stable-Baselines3 | 2.8.0 |
| PyTorch | 2.11.0 |
| NumPy | 2.4.4 |
| pandas | 3.0.2 |
| Matplotlib | 3.10.8 |
| PyYAML | 6.0.3 |
| TensorBoard | 2.20.0 |
| pytest | 9.2.0 |

These versions describe the current tested development environment, not necessarily the versions used to produce the original results.

The main `requirements.txt` is not fully version-locked.

---

## Evaluation

After training or obtaining the expected saved model files, run:

```bash
python -m src.eval.evaluate_agent
```

The evaluator prints per-agent metrics to the terminal and skips missing models.

It does not automatically regenerate `results/evaluation_results.csv`. That CSV contains the saved historical measurements used for the plots.

To regenerate the plots from the saved CSV:

```bash
python -m src.eval.plot_results
```

### Evaluation Metrics

The project records:

- Average reward
- Success rate
- Average episode length
- Out-of-bounds rate
- Baseline versus transfer-learning performance

These measurements provide an initial comparison of agent behavior under the original evaluation conditions.

---

## Historical Results

The following results are preserved from the original experiment.

They reflect **10 deterministic evaluation episodes per agent on the same fixed navigation scenario**, rather than ten independent navigation scenarios.

| Agent | Training Type | Average Reward | Success Rate | Avg Episode Length | Out-of-Bounds Rate |
|---|---|---:|---:|---:|---:|
| PPO UGV Baseline | From scratch | 207.75 | 100.00% | 65.00 | 0.00% |
| PPO UGV Transfer | UAV-to-UGV transfer | 207.67 | 100.00% | 65.00 | 0.00% |
| SAC UGV Baseline | From scratch | 208.04 | 100.00% | 66.00 | 0.00% |
| SAC UGV Transfer | UAV-to-UGV transfer | 208.13 | 100.00% | 69.00 | 0.00% |
| TD3 UGV Baseline | From scratch | 37.58 | 0.00% | 76.00 | 100.00% |
| TD3 UGV Transfer | UAV-to-UGV transfer | 37.58 | 0.00% | 76.00 | 100.00% |

For more details, see [`results/evaluation_summary.md`](results/evaluation_summary.md).

### Evaluation Plots

**Average Reward Comparison**

![Average Reward Comparison](results/plots/average_reward_comparison.png)

**Baseline vs. Transfer Average Reward**

The existing comparison plot is displayed [near the top of this README](#recorded-results-at-a-glance).

**Success Rate Comparison**

![Success Rate Comparison](results/plots/success_rate_comparison.png)

---

## Main Findings

### PPO and SAC

PPO and SAC achieved successful goal navigation in the fixed evaluation scenario.

Both baseline and transfer-learning agents reached a 100% success rate with no recorded out-of-bounds failures.

However, their baseline and transfer results were very similar.

### TD3

Both TD3 variants failed to reach the goal during the recorded evaluation and instead left the environment boundaries.

This suggests that TD3's training configuration or learned behavior requires further investigation and tuning for this setup.

### Transfer-Learning Effectiveness

The original evaluation did not demonstrate a meaningful improvement from UAV-to-UGV transfer learning.

PPO baseline and transfer results were nearly identical. SAC transfer produced a slightly higher average reward but required more steps on average.

These observations do not establish improved sample efficiency, training stability, or generalization.

Further experiments with controlled random seeds, varied navigation scenarios, and additional training comparisons are needed.

---

## Limitations and Reproducibility

This project is an early simulation-based research prototype.

### Fixed Evaluation Conditions

The original evaluations use fixed starting conditions and goals with deterministic policy actions.

Repeated evaluation episodes therefore test the same navigation scenario rather than measuring performance across unseen environments.

### Simplified Robot Dynamics

The original UAV and UGV and the modular UAV use simplified two-dimensional navigation models. In the Phase 2.2 portfolio scope, the original UGV's controls independently update X/Y velocity rather than simulating heading-based steering.

The environments do not yet include:

- Obstacle collision
- Sensor observations
- Vehicle heading or realistic steering
- Sensor noise or localization uncertainty
- Higher-fidelity robotic physics

### Experimental Reproducibility

The original training experiments lack fully documented random seeds, exact dependency versions, and repeated trials across independent seeds.

Consequently, exact reproduction of the historical training results cannot be guaranteed.

### Transfer-Learning Scope

The current transfer-learning approach copies policy parameters between models using the same algorithm.

Successful parameter transfer does not necessarily imply improved learning performance.

### Model Artifacts

Trained model archives are not tracked in Git (`models/*.zip` is ignored), so a fresh clone does not include them. Train the original models or supply compatible archives before running model evaluation. Local model files are not evidence that a clean checkout can reproduce the historical measurements.

---

## Future Work

Development is paused after Phase 2.2. The following work is outside this portfolio snapshot's completed scope:

- Heading-based UGV navigation with longitudinal acceleration and yaw-rate control.
- Runtime obstacle collisions, obstacle sensing, and sensor uncertainty.
- Navigation visualization and trajectory playback.
- Training on the modular environments with multiple independent seeds, held-out scenarios, learning curves, and comparisons of zero-shot transfer, fine-tuning, and shared representations.
- Potential ROS 2 adapters and higher-fidelity simulation, with explicit coordinate frames and control semantics.

Future experiments should retain the original results and report new measurements separately.

---

## Author

**Alexander Vargas**  
Computer Engineering Student  
California State University, San Bernardino  

GitHub: [alexvarg565](https://github.com/alexvarg565)
