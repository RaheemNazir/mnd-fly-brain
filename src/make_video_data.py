"""Simulate the runs shown in the video and keep every spike, frame by frame.

One healthy brain plus four damage patterns at 10 damage levels, all given the same
'all senses' stimulus. Spikes are stored per neuron in 5 ms frames for the first 300 ms.
Output: work/video/<pattern>.npz  (frames: levels x frames x neurons, uint8; alive; health)
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from damage import PATTERNS, Damage  # noqa: E402
from engine import FlyBrain  # noqa: E402
from panel import stim_vectors  # noqa: E402

LEVELS = [round(0.1 * i, 1) for i in range(1, 11)]
T_MS, FRAME_MS, STIM, SEED = 300.0, 5.0, 'all_senses', 0


def main():
    out = ROOT / 'work' / 'video'
    out.mkdir(parents=True, exist_ok=True)
    fb = FlyBrain('783')
    dmg = Damage()
    sv = stim_vectors(fb, dmg.z)[STIM]
    for p in ['healthy'] + PATTERNS:
        f = out / f'{p}.npz'
        if f.exists():
            continue
        levels = [0.0] if p == 'healthy' else LEVELS
        t_ms = 600.0 if p == 'healthy' else T_MS
        alive = np.stack([dmg.alive(p, lv, SEED) for lv in levels])
        health = np.stack([dmg.syn_health(p, lv, SEED) for lv in levels])
        res = fb.run(np.tile(sv, (len(levels), 1)), alive=torch.from_numpy(alive).to(fb.device),
                     syn_health=torch.from_numpy(health).to(fb.device) if p == 'synapse' else None,
                     t_run_ms=t_ms, seed=4242, frame_ms=FRAME_MS)
        frames = res['frames'].transpose(1, 0, 2)            # levels x frames x neurons
        np.savez_compressed(f, frames=frames, alive=alive, health=health, levels=np.array(levels),
                            frame_ms=FRAME_MS, stim=sv)
        print(p, frames.shape, 'spikes per level in the window:', frames.reshape(len(levels), -1).sum(1).tolist(), flush=True)


if __name__ == '__main__':
    main()
