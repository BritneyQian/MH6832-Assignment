# MH6832 Assignment 1 — Portfolio optimization in a binomial market

Run the commands from the folder containing the three Python files. Each task can be started in a fresh Python process, in any order. Keep the scripts together because Tasks 2 and 3 import the shared market and policy functions from the earlier scripts.

## Setup (macOS or Linux)

Tested with Python 3.14.7, NumPy 2.5.3 and Matplotlib 3.11.2.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy==2.5.3 matplotlib==3.11.2
```

## Reproduce the report

| Command | Experiment | Output in the current directory |
|---|---|---|
| `python task1.py` | Synchronous value iteration from zero, tolerance 1e-8 | Figure 1, `value_iteration.pdf`. Prints 320 sweeps, value 12.887505 at wealth 20, portfolio B. |
| `python task2.py` | Exact policy evaluation and greedy improvement from all A, retaining ties within 1e-12 | Figure 2, `policy_iteration.pdf`. Prints Table 1, benchmark 12.887505131 and the comparison with Task 1. |
| `python task3.py` | First-visit exploring starts and fixed epsilon-greedy control (0.05 and 0.20) | Figure 3, `exploration_sensitivity.pdf`. Prints the pilot, seven checkpoints per run, greedy actions and Table 2. |

Task 3 uses 200 pilot episodes (seed 6832), 6,000 training episodes per method (seeds 101, 202 and 303) and 3,000 fresh test episodes per final tested policy (seeds 404 and 505). Final gaps in the plot are 0.030496, 0.071538 and 0.258142, respectively. Test mean weeks to exit are 241.70 for exploring starts and 155.05 for epsilon 0.20.
