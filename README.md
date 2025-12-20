# Reinforcement Learning: Grid World Algorithms

Implementation of Value Iteration and Q-Learning for a 5×5 grid world environment.

## Environment

| Property | Value |
|----------|-------|
| Grid | 5×5 |
| Goal | (4, 4) bottom-right |
| Goal reward | +10 |
| Step reward | -1 |
| Discount (γ) | 0.9 |

## Files

- `value_iteration.py` — Model-based dynamic programming (Question 1)
- `q_learning.py` — Model-free temporal difference learning (Question 2)

## Usage

```bash
python3 value_iteration.py
python3 q_learning.py
```

## Algorithms

### Value Iteration
Computes optimal value function using Bellman optimality equation:
```
V(s) = max_a [R(s,a) + γ·V(s')]
```

### Q-Learning
Learns action-values through interaction:
```
Q(s,a) ← Q(s,a) + α[R + γ·max_a'Q(s',a') - Q(s,a)]
```
Parameters: α=0.5, ε=0.1, 1000 episodes

## Requirements

- Python 3.x
- NumPy
