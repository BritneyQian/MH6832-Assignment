import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from task1 import (wealth_grid, portfolios, feasible_portfolios, trade_one_week,
                   prob_by_up_count, gamma, initial_wealth, expected_action_value, value_iteration)
import numpy as np

indices = {w: i for i, w in enumerate(wealth_grid)}
actions = {w: feasible_portfolios(w) for w in wealth_grid}
starts = [(w, a) for w in wealth_grid for a in actions[w]]
outcomes = {}
model = {}
size = len(wealth_grid)
for w, a in starts:
    outcomes[w, a] = [trade_one_week(w, portfolios[a], k)
                      for k in range(len(prob_by_up_count))]
    row = np.zeros(size)
    mean_reward = 0.0
    for p, (_, next_w, reward) in zip(prob_by_up_count, outcomes[w, a]):
        mean_reward += p * reward
        if next_w in indices:
            row[indices[next_w]] += p
    model[w, a] = mean_reward, row

def evaluate_policy(choices, epsilon=0.0):
    # Solve the Bellman equations under the frozen policy
    rewards = np.zeros(size)
    transition = np.zeros((size, size))
    for w, a in starts:
        weight = epsilon / len(actions[w])
        if a == choices[w]:
            weight += 1 - epsilon
        reward, row = model[w, a]
        rewards[indices[w]] += weight * reward
        transition[indices[w]] += weight * row
    return np.linalg.solve(np.eye(size) - gamma * transition, rewards)

def model_value(w, a, values):
    reward, row = model[w, a]
    return reward + gamma * (row @ values)

initial_policy = {w: 'A' for w in wealth_grid}
policy = initial_policy.copy()
round_policies, round_values = [], []
x0_index = indices[initial_wealth]
tie_tolerance = 1e-12
while True:
    evaluated = evaluate_policy(policy)
    round_policies.append(policy.copy())
    round_values.append(evaluated[x0_index])
    improved = policy.copy()
    for w in wealth_grid:
        scores = {a: model_value(w, a, evaluated) for a in actions[w]}
        best = max(scores, key=scores.get)
        if scores[best] - scores[policy[w]] > tie_tolerance:
            improved[w] = best
    if improved == policy:
        break
    policy = improved
benchmark = round_values[-1]


if __name__ == '__main__':
    current_values, _, _ = value_iteration()
    error = max(abs(evaluated[indices[w]] - current_values[w]) for w in wealth_grid)
    vi_choices = {w: max(actions[w], key=lambda a: expected_action_value(w, portfolios[a], current_values))
                  for w in wealth_grid}
    print(f'Benchmark at $20: {benchmark:.9f}')
    print(f'Maximum VI–PI difference: {error:.3e}')
    assert error <= 1e-6
    print('Greedy disagreements:', [w for w in wealth_grid if vi_choices[w] != policy[w]])
    print('Table 1 | Wealth | Initial | First improvement | Final')
    for w in [10, 19, 20, 25, 29]:
        print(w, round_policies[0][w], round_policies[min(1, len(round_policies)-1)][w], policy[w], sep=' | ')
    fig, ax = plt.subplots(figsize=(6, 3))
    rounds = list(range(len(round_values)))
    ax.plot(rounds, round_values, marker='o')
    ax.set_xticks(rounds)
    ax.set(xlabel='Policy round', ylabel='Policy value at $20')
    fig.tight_layout()
    fig.savefig('policy_iteration.pdf')
    plt.close(fig)
