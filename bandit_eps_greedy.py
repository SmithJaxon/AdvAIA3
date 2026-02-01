import argparse
import numpy as np
import matplotlib.pyplot as plt


def run_epsilon_greedy(n_tasks, n_arms, n_steps, epsilons, seed=None):
    if seed is not None:
        np.random.seed(seed)

    avg_rewards = np.zeros((len(epsilons), n_steps), dtype=float)

    for e_idx, eps in enumerate(epsilons):
        rewards_sum = np.zeros(n_steps, dtype=float)
        for _ in range(n_tasks):
            q_true = np.random.normal(loc=0.0, scale=1.0, size=n_arms)
            q_est = np.zeros(n_arms, dtype=float)
            counts = np.zeros(n_arms, dtype=int)

            for t in range(n_steps):
                if np.random.random() < eps:
                    action = np.random.randint(n_arms)
                else:
                    max_value = np.max(q_est)
                    candidates = np.flatnonzero(q_est == max_value)
                    action = np.random.choice(candidates)

                reward = np.random.normal(loc=q_true[action], scale=1.0)
                counts[action] += 1
                q_est[action] += (reward - q_est[action]) / counts[action]

                rewards_sum[t] += reward

        avg_rewards[e_idx] = rewards_sum / n_tasks

    return avg_rewards


def plot_results(avg_rewards, epsilons, n_steps, out_path):
    x = np.arange(1, n_steps + 1)
    plt.figure(figsize=(8, 5))
    for e_idx, eps in enumerate(epsilons):
        plt.plot(x, avg_rewards[e_idx], label=f"epsilon={eps}")

    plt.xlabel("Plays")
    plt.ylabel("Average reward")
    plt.title("10-armed testbed: average reward")
    plt.legend()
    plt.grid(alpha=0.2)
    plt.tight_layout()

    if out_path:
        plt.savefig(out_path, dpi=150)
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="Epsilon-greedy on the 10-armed testbed")
    parser.add_argument("--tasks", type=int, default=5000, help="Number of bandit tasks")
    parser.add_argument("--arms", type=int, default=10, help="Number of arms per task")
    parser.add_argument("--steps", type=int, default=3500, help="Plays per task")
    parser.add_argument(
        "--epsilons",
        type=float,
        nargs="+",
        default=[0.1, 0.01, 0.0],
        help="Epsilon values to compare",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--out", type=str, default="epsilon_greedy_avg_reward.png", help="Output plot path")
    args = parser.parse_args()

    avg_rewards = run_epsilon_greedy(
        n_tasks=args.tasks,
        n_arms=args.arms,
        n_steps=args.steps,
        epsilons=args.epsilons,
        seed=args.seed,
    )

    plot_results(avg_rewards, args.epsilons, args.steps, args.out)

if __name__ == "__main__":
    main()
