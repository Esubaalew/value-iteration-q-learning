"""
Value Iteration Algorithm for Grid World MDP

Finds the optimal policy for a 5x5 grid world using the Bellman optimality equation.
The agent navigates to a goal state while maximizing cumulative discounted rewards.

Environment:
    - 5x5 grid, goal at (4,4)
    - Actions: UP, DOWN, LEFT, RIGHT
    - Rewards: +10 (goal), -1 (step)
    - Discount factor (γ): 0.9

Algorithm:
    Iteratively updates V(s) = max_a [R(s,a) + γ * V(s')] until convergence,
    then extracts the greedy policy from the optimal value function.
"""

import numpy as np

GRID_SIZE = 5
GAMMA = 0.9
THETA = 1e-6
GOAL_STATE = (4, 4)
GOAL_REWARD = 10
STEP_REWARD = -1

ACTIONS = {
    'UP': (-1, 0),
    'DOWN': (1, 0),
    'LEFT': (0, -1),
    'RIGHT': (0, 1)
}
ACTION_NAMES = list(ACTIONS.keys())


def is_valid_state(row, col):
    return 0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE


def get_next_state(state, action):
    row, col = state
    delta_row, delta_col = ACTIONS[action]
    new_row, new_col = row + delta_row, col + delta_col
    
    if is_valid_state(new_row, new_col):
        return (new_row, new_col)
    return state


def get_reward(next_state):
    return GOAL_REWARD if next_state == GOAL_STATE else STEP_REWARD


def value_iteration():
    V = np.zeros((GRID_SIZE, GRID_SIZE))
    iteration = 0
    
    while True:
        iteration += 1
        delta = 0
        V_new = np.copy(V)
        
        for row in range(GRID_SIZE):
            for col in range(GRID_SIZE):
                state = (row, col)
                if state == GOAL_STATE:
                    continue
                
                max_value = float('-inf')
                for action in ACTION_NAMES:
                    next_state = get_next_state(state, action)
                    reward = get_reward(next_state)
                    action_value = reward + GAMMA * V[next_state[0], next_state[1]]
                    max_value = max(max_value, action_value)
                
                V_new[row, col] = max_value
                delta = max(delta, abs(V_new[row, col] - V[row, col]))
        
        V = V_new
        if delta < THETA:
            print(f"Converged after {iteration} iterations")
            break
    
    return V


def extract_policy(V):
    policy = np.empty((GRID_SIZE, GRID_SIZE), dtype=object)
    
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            state = (row, col)
            if state == GOAL_STATE:
                policy[row, col] = 'GOAL'
                continue
            
            best_action = None
            best_value = float('-inf')
            
            for action in ACTION_NAMES:
                next_state = get_next_state(state, action)
                reward = get_reward(next_state)
                action_value = reward + GAMMA * V[next_state[0], next_state[1]]
                
                if action_value > best_value:
                    best_value = action_value
                    best_action = action
            
            policy[row, col] = best_action
    
    return policy


def print_value_function(V):
    print("\nOptimal Value Function:")
    print("-" * 45)
    for row in range(GRID_SIZE):
        print("  ".join(f"{V[row, col]:7.2f}" for col in range(GRID_SIZE)))


def print_policy(policy):
    symbols = {'UP': '↑', 'DOWN': '↓', 'LEFT': '←', 'RIGHT': '→', 'GOAL': '★'}
    
    print("\nOptimal Policy:")
    print("-" * 30)
    for row in range(GRID_SIZE):
        print("  ".join(f"  {symbols[policy[row, col]]}  " for col in range(GRID_SIZE)))
    
    print("\nPolicy (actions):")
    for row in range(GRID_SIZE):
        print("  ".join(f"{policy[row, col]:>7}" for col in range(GRID_SIZE)))


def main():
    print("=" * 50)
    print("VALUE ITERATION - 5x5 Grid World")
    print("=" * 50)
    print(f"γ={GAMMA}, goal={GOAL_STATE}, rewards: goal={GOAL_REWARD}, step={STEP_REWARD}")
    
    V = value_iteration()
    policy = extract_policy(V)
    
    print_value_function(V)
    print_policy(policy)


if __name__ == "__main__":
    main()
