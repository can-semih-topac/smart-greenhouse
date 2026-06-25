import os
import time
from pathlib import Path
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.compat.proto import event_pb2, summary_pb2
from tensorboard.summary.writer.event_file_writer import EventFileWriter

ROOT = Path(__file__).resolve().parents[1]
# Candidate run directories to scan
run_dirs = []
# ppo runs
ppo_root = ROOT / 'ppo_greenhouse_tensorboard'
if ppo_root.exists():
    for d in ppo_root.iterdir():
        if d.is_dir():
            run_dirs.append((d.name, d))
# existing tensorboard logs
tb_root = ROOT / 'logs' / 'tensorboard'
if tb_root.exists():
    for d in tb_root.rglob('*'):
        if d.is_dir() and any(p.name.startswith('events.out.tfevents') for p in d.iterdir()):
            # use folder name as run label relative to tb_root
            rel = d.relative_to(tb_root)
            run_dirs.append((str(rel), d))

out_root = ROOT / 'logs' / 'tensorboard_cumulative'
out_root.mkdir(parents=True, exist_ok=True)

processed = 0
for run_name, run_path in run_dirs:
    # read ep_rew_mean
    try:
        ea = EventAccumulator(str(run_path))
        ea.Reload()
    except Exception as e:
        print('Skipping', run_name, 'read error', e)
        continue
    tags = ea.Tags().get('scalars', [])
    tag = 'rollout/ep_rew_mean'
    if tag not in tags:
        print('Skipping', run_name, 'no', tag)
        continue
    events = ea.Scalars(tag)
    if not events:
        print('Skipping', run_name, 'no events')
        continue
    steps = [e.step for e in events]
    vals = [e.value for e in events]
    # cumulative
    cum = []
    s = 0.0
    for v in vals:
        s += float(v)
        cum.append(s)
    # write to new event file in out_root/run_name
    dst = out_root / str(run_name)
    dst.mkdir(parents=True, exist_ok=True)
    # create EventFileWriter
    writer = EventFileWriter(str(dst))
    for step, value, wall in zip(steps, cum, [e.wall_time for e in events]):
        summary = summary_pb2.Summary(value=[summary_pb2.Summary.Value(tag='cumulative/rollout/ep_rew_mean', simple_value=float(value))])
        event = event_pb2.Event(wall_time=float(wall), step=int(step), summary=summary)
        try:
            writer.add_event(event)
        except Exception as e:
            print('Write error', run_name, e)
    writer.flush()
    writer.close()
    processed += 1
    print('Wrote cumulative for', run_name, '->', dst)

print('Done. wrote', processed, 'runs to', out_root)