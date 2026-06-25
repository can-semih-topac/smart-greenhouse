import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import gymnasium as gym

from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from greenhouse.env import LettuceGreenHouse


# ==================================================
# denemek istediğim parametreşer
# ==================================================

EXPERIMENT_NAME = "best"

COST_PARAMS = {
   
}

LEARNING_RATE = 5e-4
GAMMA = 0.95
ENT_COEF = "auto"

TOTAL_TIMESTEPS = 10000





# ==================================================
# COST → REWARD WRAPPER
# env düşük cost iy olarak biliyor fakat sac yüksek reward iyi olarak biliyor. Araya wrapper koyarak birbirini anlamasın yani aynı anda olmasını sağladık.
# ==================================================

class CostToRewardWrapper(gym.Wrapper):
    """
    Orijinal greenhouse env cost döndürüyor.
    SAC reward'u maksimize ettiği için reward = -cost yapıyoruz.
    """

    def step(self, action):
        obs, cost, terminated, truncated, info = self.env.step(action)
        reward = -float(cost)
        info["raw_cost"] = float(cost)
        return obs, reward, terminated, truncated, info


# ==================================================
# ENV OLUŞTURMA
# ==================================================

def make_env(log_dir, seed=42, testing="none"):
    env = LettuceGreenHouse(
        growing_days=5,
        model_type="rk4",
        disturbance_profiles_type="multiple",
        noisy_disturbance=True,
        testing=testing,
        clip_action_variation=True,
        cost_parameters_dict=COST_PARAMS
    )

    env = CostToRewardWrapper(env)
    env.reset(seed=seed)
    env = Monitor(env, filename=os.path.join(log_dir, "monitor.csv"))

    return env


# ==================================================
# MODEL DEĞERLENDİRME
# ==================================================

def evaluate_model(model_path, n_episodes=5):
    eval_log_dir = os.path.join("logs", EXPERIMENT_NAME, "evaluation")
    os.makedirs(eval_log_dir, exist_ok=True)

    env = make_env(
        log_dir=eval_log_dir,
        seed=100,
        testing="random"
    )

    model = SAC.load(model_path)

    episode_records = []
    step_records = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=100 + ep)
        done = False

        total_reward = 0
        total_cost = 0
        total_action_change = 0
        previous_action = np.zeros(env.action_space.shape)

        step = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)

            next_obs, reward, terminated, truncated, info = env.step(action)

            action_change = np.mean(np.abs(action - previous_action))

            total_reward += reward
            total_cost += info["raw_cost"]
            total_action_change += action_change

            step_records.append({
                "experiment": EXPERIMENT_NAME,
                "episode": ep,
                "step": step,
                "reward": reward,
                "raw_cost": info["raw_cost"],
                "action_change": action_change,
                "action_0": action[0],
                "action_1": action[1],
                "action_2": action[2],
                "state_0_biomass": next_obs[0],
                "state_1_co2": next_obs[1],
                "state_2_temperature": next_obs[2],
                "state_3_humidity": next_obs[3],
            })

            obs = next_obs
            previous_action = action
            step += 1
            done = terminated or truncated

        episode_records.append({
            "experiment": EXPERIMENT_NAME,
            "episode": ep,
            "total_reward": total_reward,
            "total_cost": total_cost,
            "mean_action_change": total_action_change / step,
            "episode_length": step
        })

    episode_df = pd.DataFrame(episode_records)
    step_df = pd.DataFrame(step_records)

    episode_df.to_csv(f"results/{EXPERIMENT_NAME}_episode_results.csv", index=False)
    step_df.to_csv(f"results/{EXPERIMENT_NAME}_step_results.csv", index=False)

    print("\nDeğerlendirme sonuçları:")
    print(episode_df)

    return episode_df, step_df


# ==================================================
# RANDOM AGENT KARŞILAŞTIRMASI
# SAC gerçekten öğenebildi mi yoksa herkese mi aynı cevap geliyor?
# ==================================================

def evaluate_random_agent(n_episodes=5):
    eval_log_dir = os.path.join("logs", "random_agent")
    os.makedirs(eval_log_dir, exist_ok=True)

    env = make_env(
        log_dir=eval_log_dir,
        seed=200,
        testing="random"
    )

    records = []

    for ep in range(n_episodes):
        obs, info = env.reset(seed=200 + ep)
        done = False

        total_reward = 0
        total_cost = 0
        step = 0

        while not done:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            total_cost += info["raw_cost"]
            step += 1
            done = terminated or truncated

        records.append({
            "experiment": "random_agent",
            "episode": ep,
            "total_reward": total_reward,
            "total_cost": total_cost,
            "mean_action_change": np.nan,
            "episode_length": step
        })

    random_df = pd.DataFrame(records)
    random_df.to_csv("results/random_agent_results.csv", index=False)

    print("\nRandom agent sonuçları:")
    print(random_df)

    return random_df


# ==================================================
# GRAFİKLER
# ==================================================

def plot_current_experiment():
    import matplotlib.pyplot as plt

    step_path = f"results/{EXPERIMENT_NAME}_step_results.csv"
    episode_path = f"results/{EXPERIMENT_NAME}_episode_results.csv"
    random_path = "results/random_agent_results.csv"

    step_df = pd.read_csv(step_path)
    episode_df = pd.read_csv(episode_path)

    os.makedirs("figures", exist_ok=True)

    # 1. Episode reward
    plt.figure(figsize=(8, 5))
    plt.plot(episode_df["episode"], episode_df["total_reward"], marker="o")
    plt.title(f"{EXPERIMENT_NAME} - Episode Total Reward")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"figures/{EXPERIMENT_NAME}_episode_reward.png")
    plt.show()

    # 2. Cost grafiği
    plt.figure(figsize=(8, 5))
    plt.plot(episode_df["episode"], episode_df["total_cost"], marker="o")
    plt.title(f"{EXPERIMENT_NAME} - Episode Total Cost")
    plt.xlabel("Episode")
    plt.ylabel("Total Cost")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"figures/{EXPERIMENT_NAME}_episode_cost.png")
    plt.show()

    # 3. Sıcaklık state grafiği
    plt.figure(figsize=(10, 5))
    first_ep = step_df[step_df["episode"] == 0]
    plt.plot(first_ep["step"], first_ep["state_2_temperature"])
    plt.title(f"{EXPERIMENT_NAME} - Temperature Change")
    plt.xlabel("Step")
    plt.ylabel("Temperature")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"figures/{EXPERIMENT_NAME}_temperature.png")
    plt.show()

    # 4. Aksiyon grafiği
    plt.figure(figsize=(10, 5))
    plt.plot(first_ep["step"], first_ep["action_0"], label="Action 0")
    plt.plot(first_ep["step"], first_ep["action_1"], label="Action 1")
    plt.plot(first_ep["step"], first_ep["action_2"], label="Action 2")
    plt.title(f"{EXPERIMENT_NAME} - Actions")
    plt.xlabel("Step")
    plt.ylabel("Action Value")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"figures/{EXPERIMENT_NAME}_actions.png")
    plt.show()

    # 5. Action change grafiği
    plt.figure(figsize=(10, 5))
    plt.plot(first_ep["step"], first_ep["action_change"])
    plt.title(f"{EXPERIMENT_NAME} - Action Change")
    plt.xlabel("Step")
    plt.ylabel("Mean Action Change")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"figures/{EXPERIMENT_NAME}_action_change.png")
    plt.show()

    # 6. Random agent karşılaştırması
    if os.path.exists(random_path):
        random_df = pd.read_csv(random_path)

        comparison = pd.concat([
            episode_df[["experiment", "total_reward", "total_cost"]],
            random_df[["experiment", "total_reward", "total_cost"]]
        ])

        summary = comparison.groupby("experiment").mean().reset_index()

        plt.figure(figsize=(7, 5))
        plt.bar(summary["experiment"], summary["total_reward"])
        plt.title("SAC vs Random Agent - Average Reward")
        plt.ylabel("Average Total Reward")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"figures/{EXPERIMENT_NAME}_vs_random_reward.png")
        plt.show()

        plt.figure(figsize=(7, 5))
        plt.bar(summary["experiment"], summary["total_cost"])
        plt.title("SAC vs Random Agent - Average Cost")
        plt.ylabel("Average Total Cost")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"figures/{EXPERIMENT_NAME}_vs_random_cost.png")
        plt.show()




def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs("figures", exist_ok=True)

    print("\nAktif deney:")
    print("Experiment:", EXPERIMENT_NAME)
    print("Learning Rate:", LEARNING_RATE)
    print("Gamma:", GAMMA)
    print("Entropy Coef:", ENT_COEF)
    print("Cost Params:", COST_PARAMS)
    print("Total Timesteps:", TOTAL_TIMESTEPS)

    log_dir = os.path.join("logs", EXPERIMENT_NAME)
    os.makedirs(log_dir, exist_ok=True)

    env = make_env(log_dir=log_dir, seed=42, testing="none")

    model = SAC(
        policy="MlpPolicy",
        env=env,
        learning_rate=LEARNING_RATE,
        buffer_size=100000,
        learning_starts=1000,
        batch_size=256,
        tau=0.005,
        gamma=GAMMA,
        train_freq=1,
        gradient_steps=1,
        ent_coef=ENT_COEF,
        verbose=1,
        tensorboard_log=os.path.join("logs", "tensorboard")
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        tb_log_name=EXPERIMENT_NAME
    )

    model_path = os.path.join("models", EXPERIMENT_NAME)
    model.save(model_path)

    print("\nModel kaydedildi:", model_path)

    evaluate_model(model_path=model_path, n_episodes=5)
    evaluate_random_agent(n_episodes=5)
    plot_current_experiment()

    print("\nTamamlandı.")
    print("TensorBoard için:")
    print("tensorboard --logdir logs/tensorboard")


if __name__ == "__main__":
    main()