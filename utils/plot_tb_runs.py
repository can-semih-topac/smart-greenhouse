from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib.pyplot as plt
import numpy as np
import os
from pathlib import Path

RUNS = {
    "PPO_20": "ppo_greenhouse_tensorboard/PPO_20",
    "PPO_7": "ppo_greenhouse_tensorboard/PPO_7",
    "TQC": "logs/tensorboard/final/TQC_2",
    "SAC": "logs/tensorboard/best_1",
}

TAG = "rollout/ep_rew_mean"


def load_scalar_from_eventdir(event_dir, tag=TAG):
    if not os.path.exists(event_dir):
        return [], []
    # find the latest events file in the directory
    files = sorted(Path(event_dir).glob('events.out.tfevents.*'))
    if not files:
        return [], []
    ea = EventAccumulator(str(event_dir))
    ea.Reload()
    tags = ea.Tags().get('scalars', [])
    if tag not in tags:
        return [], []
    events = ea.Scalars(tag)
    steps = [e.step for e in events]
    vals = [e.value for e in events]
    return steps, vals


os.makedirs("figures", exist_ok=True)

# Plot ep_rew_mean
plt.figure(figsize=(10, 6))
for name, path in RUNS.items():
    steps, vals = load_scalar_from_eventdir(path)
    if vals:
        plt.plot(steps, vals, label=name)
plt.xlabel('Step')
plt.ylabel(TAG)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('figures/compare_ep_rew_mean.png')
print('Saved figures/compare_ep_rew_mean.png')

# Plot cumulative (per recorded point)
plt.figure(figsize=(10, 6))
for name, path in RUNS.items():
    _, vals = load_scalar_from_eventdir(path)
    if vals:
        cum = np.cumsum(vals)
        plt.plot(range(len(cum)), cum, label=name)
plt.xlabel('Recorded point')
plt.ylabel('Cumulative ' + TAG)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('figures/compare_cumulative_ep_rew_mean.png')
print('Saved figures/compare_cumulative_ep_rew_mean.png')

print('Done')
