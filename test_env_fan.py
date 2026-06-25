from greenhouse.env import LettuceGreenHouse
import numpy as np

env = LettuceGreenHouse(growing_days=1, model_type='euler', testing='deterministic')
obs, _ = env.reset()

u_max = env.action_space.high

# Define actions: heater only, fan only, both
actions = {
    'heater_only': np.array([0.0, 0.0, float(u_max[2])]),
    'fan_only': np.array([0.0, float(u_max[1]), 0.0]),
    'both': np.array([0.0, float(u_max[1]), float(u_max[2])]),
}

print('Initial state:', obs)
for name, a in actions.items():
    env.reset()
    print(f"\nAction: {name} -> {a}")
    for i in range(5):
        obs, r, done, trunc, info = env.step(a)
        print(f" step {i+1}: temp={obs[2]:.3f}, reward={r:.3f}")
        if done or trunc:
            break
