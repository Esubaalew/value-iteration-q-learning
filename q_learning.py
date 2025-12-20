"""
Q-Learning Algorithm for Grid World Environment

Learns optimal action-values through trial-and-error interaction with a 5x5 grid world.
Uses temporal difference learning to update Q-values without requiring a model.

Environment:
    - 5x5 grid, start at (0,0), goal at (4,4)
    - Actions: UP, DOWN, LEFT, RIGHT
    - Rewards: +10 (goal), -1 (step)

Hyperparameters:
    - Learning rate (α): 0.5
    - Discount factor (γ): 0.9
    - Exploration rate (ε): 0.1
    - Episodes: 1000

Update Rule:
    Q(s,a) ← Q(s,a) + α[R + γ·max_a'Q(s',a') - Q(s,a)]
"""

import numpy as np
import random

np.random.seed(42)
random.seed(42)

GRID_SIZE = 5
ALPHA = 0.5
GAMMA = 0.9
EPSILON = 0.1
NUM_EPISODES = 1000
MAX_STEPS = 100

GOAL_STATE = (4, 4)
START_STATE = (0, 0)
GOAL_REWARD = 10
STEP_REWARD = -1

ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1)}
ACTION_NAMES = {0: 'UP', 1: 'DOWN', 2: 'LEFT', 3: 'RIGHT'}
NUM_ACTIONS = len(ACTIONS)


def is_valid_state(row, col):
    return 0 <= row < GRID_SIZE and 0 <= col < GRID_SIZE


def step(state, action):
    row, col = state
    delta_row, delta_col = ACTIONS[action]
    new_row, new_col = row + delta_row, col + delta_col
    
    next_state = (new_row, new_col) if is_valid_state(new_row, new_col) else state
    reward = GOAL_REWARD if next_state == GOAL_STATE else STEP_REWARD
    
    return next_state, reward


def choose_action(Q, state):
    if random.random() < EPSILON:
        return random.randint(0, NUM_ACTIONS - 1)
    
    q_values = [Q[state, a] for a in range(NUM_ACTIONS)]
    max_q = max(q_values)
    best_actions = [a for a in range(NUM_ACTIONS) if Q[state, a] == max_q]
    return random.choice(best_actions)


def initialize_q_table():
    return {(state, action): 0.0 
            for row in range(GRID_SIZE) 
            for col in range(GRID_SIZE)
            for state in [(row, col)]
            for action in range(NUM_ACTIONS)}


def q_learning():
    Q = initialize_q_table()
    episode_rewards = []
    
    print(f"Training for {NUM_EPISODES} episodes...\n")
    
    for episode in range(NUM_EPISODES):
        state = START_STATE
        total_reward = 0
        
        for _ in range(MAX_STEPS):
            if state == GOAL_STATE:
                break
                
            action = choose_action(Q, state)
            next_state, reward = step(state, action)
            
            max_next_q = max(Q[next_state, a] for a in range(NUM_ACTIONS))
            td_target = reward + GAMMA * max_next_q
            Q[state, action] += ALPHA * (td_target - Q[state, action])
            
            state = next_state
            total_reward += reward
        
        episode_rewards.append(total_reward)
        
        if (episode + 1) % 100 == 0:
            avg = np.mean(episode_rewards[-100:])
            print(f"Episode {episode + 1:4d} | Avg reward (last 100): {avg:6.2f}")
    
    return Q, episode_rewards


def extract_policy(Q):
    policy = np.empty((GRID_SIZE, GRID_SIZE), dtype=object)
    
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            state = (row, col)
            if state == GOAL_STATE:
                policy[row, col] = 'GOAL'
            else:
                best_action = max(range(NUM_ACTIONS), key=lambda a: Q[state, a])
                policy[row, col] = ACTION_NAMES[best_action]
    
    return policy


def print_q_values(Q):
    print("\nLearned Q-Values (max per state):")
    print("-" * 45)
    for row in range(GRID_SIZE):
        values = [max(Q[(row, col), a] for a in range(NUM_ACTIONS)) for col in range(GRID_SIZE)]
        print("  ".join(f"{v:7.2f}" for v in values))
    
    print("\nQ-Values by state-action:")
    print("-" * 50)
    for row in range(GRID_SIZE):
        for col in range(GRID_SIZE):
            state = (row, col)
            q_str = ", ".join(f"{ACTION_NAMES[a][:1]}:{Q[state,a]:5.2f}" for a in range(NUM_ACTIONS))
            print(f"  ({row},{col}): [{q_str}]")


def print_policy(policy):
    symbols = {'UP': '↑', 'DOWN': '↓', 'LEFT': '←', 'RIGHT': '→', 'GOAL': '★'}
    
    print("\nLearned Policy:")
    print("-" * 30)
    for row in range(GRID_SIZE):
        print("  ".join(f"  {symbols[policy[row, col]]}  " for col in range(GRID_SIZE)))


def main():
    print("=" * 50)
    print("Q-LEARNING - 5x5 Grid World")
    print("=" * 50)
    print(f"α={ALPHA}, γ={GAMMA}, ε={EPSILON}, episodes={NUM_EPISODES}")
    print(f"start={START_STATE}, goal={GOAL_STATE}\n")
    
    Q, rewards = q_learning()
    policy = extract_policy(Q)
    
    print_q_values(Q)
    print_policy(policy)
    
    print("\nTraining Summary:")
    print(f"  First 100 episodes avg: {np.mean(rewards[:100]):.2f}")
    print(f"  Last 100 episodes avg:  {np.mean(rewards[-100:]):.2f}")


if __name__ == "__main__":
    main()
