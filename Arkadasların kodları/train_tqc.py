import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
from sb3_contrib import TQC
from stable_baselines3.common.monitor import Monitor
from greenhouse.env import LettuceGreenHouse

experiment_name = "final"

os.makedirs("models", exist_ok=True)
os.makedirs("logs/monitorfinal", exist_ok=True)
os.makedirs("logs/tensorboard", exist_ok=True)

env = LettuceGreenHouse(
    growing_days=5,
    model_type="rk4",
    disturbance_profiles_type="multiple",
    noisy_disturbance=True,
    clip_action_variation=False,
    cost_parameters_dict={
        "c_u": np.array([1e3, 1e4, 1e4]),
        "w_y": np.array([1e4, 1e4, 1e5, 1e5]),
        "w_du": np.array([1e2, 1e2, 1e2])
    }
)

env = Monitor(env, filename=f"logs/monitorfinal/{experiment_name}.csv")

model = TQC(
    policy="MlpPolicy",
    env=env,
    learning_rate=5e-4,
    buffer_size=100000,
    learning_starts=1000,
    batch_size=256,
    tau=0.005,
    gamma=0.99,
    train_freq=1,
    gradient_steps=1,
    ent_coef=0.01,
    top_quantiles_to_drop_per_net=2,
    verbose=1,
    tensorboard_log=f"logs/tensorboard/{experiment_name}/",
    seed=42
)

model.learn(total_timesteps=20000)

model.save(f"models/{experiment_name}")

print(f"TQC eğitimi tamamlandı: {experiment_name}")