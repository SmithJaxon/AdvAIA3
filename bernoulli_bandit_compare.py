import argparse
import numpy as np
import matplotlib.pyplot as plt


def select_argmax_random_tie(values, rng):
    max_value = np.max(values)
    candidates = np.flatnonzero(values == max_value)
    return rng.choice(candidates)


def run_experiment(n_tasks, n_arms, n_steps, epsilon, temperature, seed=None):
    rng = np.random.default_rng(seed)

    methods = ["epsilon-greedy", "softmax", "ucb1"]
    avg_rewards = {method: np.zeros(n_steps, dtype=float) for method in methods}
    optimal_actions = {method: np.zeros(n_steps, dtype=float) for method in methods}

    for _ in range(n_tasks):
        p = rng.uniform(0.0, 1.0, size=n_arms)
        best_value = np.max(p)
        optimal_arms = np.flatnonzero(p == best_value)

        for method in methods:
            q_est = np.zeros(n_arms, dtype=float)
            counts = np.zeros(n_arms, dtype=int)
            rewards_sum = avg_rewards[method]
            optimal_sum = optimal_actions[method]

            for t in range(n_steps):
                if method == "epsilon-greedy":
                    if rng.random() < epsilon:
                        action = rng.integers(n_arms)
                    else:
                        action = select_argmax_random_tie(q_est, rng)
                elif method == "softmax":
                    tau = max(temperature, 1e-8)
                    logits = q_est / tau
                    logits -= np.max(logits)
                    probs = np.exp(logits)
                    probs /= np.sum(probs)
                    action = rng.choice(n_arms, p=probs)
                else:  # ucb1
                    if np.any(counts == 0):
                        action = rng.choice(np.flatnonzero(counts == 0))
                    else:
                        bonus = np.sqrt(2.0 * np.log(t + 1) / counts)
                        action = select_argmax_random_tie(q_est + bonus, rng)

                reward = 1.0 if rng.random() < p[action] else 0.0
                counts[action] += 1
                q_est[action] += (reward - q_est[action]) / counts[action]
                rewards_sum[t] += reward
                optimal_sum[t] += 1.0 if action in optimal_arms else 0.0

    for method in avg_rewards:
        avg_rewards[method] /= n_tasks
        optimal_actions[method] = 100.0 * optimal_actions[method] / n_tasks

    return avg_rewards, optimal_actions


def plot_avg_reward(avg_rewards, n_steps, out_path):
    x = np.arange(1, n_steps + 1)
    plt.figure(figsize=(8, 5))

    for label, rewards in avg_rewards.items():
        plt.plot(x, rewards, label=label)

    plt.xlabel("Plays")
    plt.ylabel("Average reward")
    plt.title("5-armed Bernoulli bandit: average reward")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    if out_path:
        plt.savefig(out_path, dpi=150)
    plt.show()


def plot_optimal_actions(optimal_actions, n_steps, out_path):
    x = np.arange(1, n_steps + 1)
    plt.figure(figsize=(8, 5))

    for label, rates in optimal_actions.items():
        plt.plot(x, rates, label=label)

    plt.xlabel("Plays")
    plt.ylabel("Optimal action (%)")
    plt.title("5-armed Bernoulli bandit: optimal action rate")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    if out_path:
        plt.savefig(out_path, dpi=150)
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Bernoulli bandit comparison")
    parser.add_argument("--tasks", type=int, default=1000, help="Number of bandit problems")
    parser.add_argument("--arms", type=int, default=5, help="Number of arms")
    parser.add_argument("--steps", type=int, default=1000, help="Plays per problem")
    parser.add_argument("--epsilon", type=float, default=0.1, help="Epsilon for epsilon-greedy")
    parser.add_argument("--temperature", type=float, default=0.1, help="Softmax temperature")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--out-reward", type=str, default="bernoulli_bandit_compare.png", help="Average reward plot path")
    parser.add_argument("--out-optimal", type=str, default="bernoulli_bandit_optimal.png", help="Optimal action plot path")
    args = parser.parse_args()

    avg_rewards, optimal_actions = run_experiment(
        n_tasks=args.tasks,
        n_arms=args.arms,
        n_steps=args.steps,
        epsilon=args.epsilon,
        temperature=args.temperature,
        seed=args.seed,
    )

    plot_avg_reward(avg_rewards, args.steps, args.out_reward)
    plot_optimal_actions(optimal_actions, args.steps, args.out_optimal)


if __name__ == "__main__":
    main()
