import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
# Weekly up probabilities for the 10 stocks
up_probs = [0.55, 0.56, 0.57, 0.58, 0.59, 0.60, 0.61, 0.62, 0.63, 0.64]

# Weekly returns in the up and down states
up_return = 0.20
down_return = -0.20

# Dollar amount invested in each stock
portfolio_a = [1] * 10
portfolio_b = [2] * 10

# Set the lower exit threshold, starting wealth, and upper exit threshold
lower_bound = 10
initial_wealth = 20
upper_bound = 30

# Use whole-dollar wealth levels for states where trading continues
wealth_grid = list(range(lower_bound, upper_bound))

def project_wealth(post_trade_wealth):
    # Check the exit thresholds before projecting onto the grid
    if post_trade_wealth < lower_bound:
        return "Low"
    if post_trade_wealth >= upper_bound:
        return "High"

    # Round down to the next week's whole-dollar budget
    return int(post_trade_wealth)

import math

# Set the risk-aversion parameter
alpha = 0.05

def immediate_reward(post_trade_wealth):
    # Calculate utility using wealth before projection
    return 1 - math.exp(-alpha * post_trade_wealth)

def trade_one_week(wealth, portfolio, number_up):
    # Count the stocks that go down
    number_down = len(portfolio) - number_up

    # Both portfolios invest the same amount in each stock
    amount_per_stock = portfolio[0]

    # Calculate the dollar gain or loss and post-trade wealth
    gain = number_up * amount_per_stock * up_return
    loss = number_down * amount_per_stock * down_return
    post_trade_wealth = round(wealth + gain + loss, 2)

    # Use the same post-trade wealth to determine the next state and reward
    next_state = project_wealth(post_trade_wealth)
    reward = immediate_reward(post_trade_wealth)

    return post_trade_wealth, next_state, reward

from itertools import product

# Store the probability of exactly k stocks going up at index k
prob_by_up_count = [0.0] * (len(up_probs) + 1)

# Enumerate all combinations of weekly outcomes: 1 = up, 0 = down
for outcome in product([0, 1], repeat=len(up_probs)):
    outcome_prob = 1.0

    # Multiply the probabilities of the individual stock outcomes
    for went_up, up_prob in zip(outcome, up_probs):
        if went_up == 1:
            outcome_prob *= up_prob
        else:
            outcome_prob *= 1 - up_prob

    # Add this outcome's probability to the corresponding up count
    number_up = sum(outcome)
    prob_by_up_count[number_up] += outcome_prob

# Set the weekly discount factor
gamma = 0.95

def expected_action_value(wealth, portfolio, values):
    action_value = 0.0

    for number_up in range(len(prob_by_up_count)):
        probability = prob_by_up_count[number_up]
        post_trade_wealth, next_state, reward = trade_one_week(
            wealth, portfolio, number_up
        )

        # Terminal states have zero future value
        future_value = values.get(next_state, 0.0)
        action_value += probability * (reward + gamma * future_value)

    return action_value

# Store the two portfolios by name
portfolios = {
    "A": portfolio_a,
    "B": portfolio_b,
}

def feasible_portfolios(wealth):
    # Keep portfolios whose total investment fits the current budget
    available = []
    for name, portfolio in portfolios.items():
        if sum(portfolio) <= wealth:
            available.append(name)
    return available


def value_iteration_sweep(old_values):
    # Store the new values separately so all updates use the same old values
    new_values = {}

    for wealth in wealth_grid:
        action_values = []

        for name in feasible_portfolios(wealth):
            portfolio = portfolios[name]
            action_value = expected_action_value(wealth, portfolio, old_values)
            action_values.append(action_value)

        new_values[wealth] = max(action_values)

    return new_values

def value_iteration():
    # Set the stopping tolerance and start from V0 = 0
    tolerance = 1e-8
    current_values = {wealth: 0.0 for wealth in wealth_grid}

    # Record V0(x0) for Figure 1
    value_history = [current_values[initial_wealth]]
    sweep_count = 0

    while True:
        next_values = value_iteration_sweep(current_values)

        # Find the largest absolute change across all wealth states
        max_change = 0.0
        for wealth in wealth_grid:
            change = abs(next_values[wealth] - current_values[wealth])
            max_change = max(max_change, change)

        # Keep the new values and record the result at initial wealth
        current_values = next_values
        sweep_count += 1
        value_history.append(current_values[initial_wealth])

        if max_change <= tolerance:
            break
    return current_values, value_history, max_change

if __name__ == '__main__':
    current_values, value_history, max_change = value_iteration()
    print("Sweeps:", len(value_history)-1, "Final change:", max_change)


    # Compare feasible portfolios using the converged value estimates
    final_action_values = {}

    for name in feasible_portfolios(initial_wealth):
        final_action_values[name] = expected_action_value(
            initial_wealth, portfolios[name], current_values
        )

    greedy_portfolio = max(final_action_values, key=final_action_values.get)

    print(f"Final value at $20: {current_values[initial_wealth]:.6f}")
    print("Greedy portfolio at $20:", greedy_portfolio)

    # Plot the value at initial wealth from sweep 0 onward
    sweep_numbers = range(len(value_history))

    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(sweep_numbers, value_history)
    ax.set_xlabel("Sweep number")
    ax.set_ylabel(r"$V_k(20)$")
    fig.tight_layout()

    # Save a PDF copy for the LaTeX report
    fig.savefig("value_iteration.pdf")
    plt.close(fig)
