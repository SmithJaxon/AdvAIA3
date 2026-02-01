# Multi-Armed Bandits Experiments

Reproduces epsilon-greedy results from Sutton & Barto and compares epsilon-greedy, softmax, and UCB1 on a Bernoulli bandit.

## Setup

```
pip install -r requirements.txt
```

## Scripts

### 10-armed testbed (epsilon-greedy)

```
python bandit_eps_greedy.py
```

Outputs `epsilon_greedy_avg_reward.png` and shows the plot.

### 5-armed Bernoulli comparison

```
python bernoulli_bandit_compare.py
```

Outputs `bernoulli_bandit_compare.png` and `bernoulli_bandit_optimal.png`.

## Common options

Both scripts support CLI flags. Example:

```
python bernoulli_bandit_compare.py --tasks 1000 --steps 1000 --epsilon 0.1 --temperature 0.1
```

## VS Code

Use the launch configs in `.vscode/launch.json` to run either script.
