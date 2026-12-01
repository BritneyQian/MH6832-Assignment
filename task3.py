import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from task1 import up_probs, gamma, initial_wealth
from task2 import actions, starts, outcomes, initial_policy, benchmark, x0_index, evaluate_policy
from random import Random


def simulate_episode(choices, epsilon, rng, start=None):
    # Exploring starts supply both the initial state and the first action
    wealth, forced_action = start if start is not None else (initial_wealth, None)
    episode = []
    while wealth in actions:
        if forced_action is not None:
            action = forced_action
            forced_action = None
        elif epsilon > 0 and rng.random() < epsilon:
            action = rng.choice(actions[wealth])
        else:
            action = choices[wealth]
        # Sample each stock independently using its own up probability
        number_up = sum(rng.random() < p for p in up_probs)
        _, next_wealth, reward = outcomes[wealth, action][number_up]
        episode.append((wealth, action, reward))
        wealth = next_wealth
    return episode, wealth

checkpoints = [10, 50, 100, 500, 1000, 3000, 6000]
settings = [('Exploring starts', 0.0, True, 101),
            ('Epsilon = 0.05', 0.05, False, 202),
            ('Epsilon = 0.20', 0.20, False, 303)]

def train_mc(epsilon, exploring_starts, seed):
    rng = Random(seed)
    choices = initial_policy.copy()
    q = dict.fromkeys(starts, 0.0)
    visits = dict.fromkeys(starts, 0)
    snapshots = []
    for n in range(1, checkpoints[-1] + 1):
        start = rng.choice(starts) if exploring_starts else None
        episode, _ = simulate_episode(choices, epsilon, rng, start)

        # Backward traversal overwrites repeated pairs with their earliest return
        first_returns = {}
        discounted_return = 0.0
        for wealth, action, reward in reversed(episode):
            discounted_return = reward + gamma * discounted_return
            first_returns[wealth, action] = discounted_return

        # Update sample means before improving the policy at visited states
        for pair, observed_return in first_returns.items():
            visits[pair] += 1
            q[pair] += (observed_return - q[pair]) / visits[pair]
        for wealth in {w for w, _ in first_returns}:
            # Action order breaks ties in favor of A
            choices[wealth] = max(actions[wealth], key=lambda a: q[wealth, a])
        if n in checkpoints:
            value = evaluate_policy(choices, epsilon)[x0_index]
            gap = benchmark - value
            assert gap >= -1e-10
            snapshots.append((n, max(0.0, gap), choices[initial_wealth]))
    return choices, snapshots

if __name__ == '__main__':
    # Pilot episode lengths with a separate seed before training
    pilot_rng = Random(6832)
    pilot_lengths = [len(simulate_episode(initial_policy, 0.1, pilot_rng)[0])
                     for _ in range(200)]
    print(f'Pilot (seed 6832, 200 episodes): mean {np.mean(pilot_lengths):.2f} weeks, '
          f'90th percentile {np.percentile(pilot_lengths, 90):.0f} weeks')

    results = {}
    fig, ax = plt.subplots(figsize=(6, 3))
    for label, epsilon, exploring_starts, seed in settings:
        choices, snapshots = train_mc(epsilon, exploring_starts, seed)
        results[label] = choices
        ax.plot([n for n, _, _ in snapshots], [gap for _, gap, _ in snapshots],
                marker='o', label=label)
        print(f'{label}, seed {seed}: (episodes, gap, greedy action at $20)')
        print([(n, round(float(gap), 6), a) for n, gap, a in snapshots])
    ax.set_xscale('log')
    ax.set(xlabel='Training episodes (log scale)', ylabel='Optimality gap at $20')
    ax.legend()
    fig.tight_layout()
    fig.savefig('exploration_sensitivity.pdf')
    plt.close(fig)

    # Table 2 uses equal numbers of fresh episodes from $20
    n_test = 3000
    print(f'Table 2 | {n_test} fresh episodes per policy')
    print('Policy | Lower exit | Upper exit | Mean weeks')
    for label, epsilon, seed in [('Exploring starts', 0.0, 404),
                                 ('Epsilon = 0.20', 0.20, 505)]:
        rng = Random(seed)
        low = total_weeks = 0
        for _ in range(n_test):
            episode, terminal = simulate_episode(results[label], epsilon, rng)
            low += terminal == 'Low'
            total_weeks += len(episode)
        print(f'{label} | {low/n_test:.4f} | {1-low/n_test:.4f} | {total_weeks/n_test:.2f}')
