"""Spikes for the random-damage control shown in the film.

Same stimulus ('all senses'), same number of silenced neurons as the full MND-type pattern
(1,409), but chosen at random from the whole brain. Stored in 5 ms frames like the other
video data. Output: work/video/rand_motor.npz
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from damage import Damage  # noqa: E402
from engine import FlyBrain  # noqa: E402
from panel import stim_vectors  # noqa: E402


def main():
    fb = FlyBrain('783')
    dmg = Damage()
    sv = stim_vectors(fb, dmg.z)['all_senses']
    alive = np.stack([dmg.alive('rand_motor', 1.0, 0)])
    res = fb.run(np.tile(sv, (1, 1)), alive=torch.from_numpy(alive).to(fb.device), t_run_ms=600.0, seed=4242,
                 frame_ms=5.0)
    frames = res['frames'].transpose(1, 0, 2)
    np.savez_compressed(ROOT / 'work' / 'video' / 'rand_motor.npz', frames=frames, alive=alive,
                        health=np.ones_like(alive, dtype=np.float32), levels=np.array([1.0]), frame_ms=5.0, stim=sv)
    print('rand_motor', frames.shape, 'silenced', int((~alive).sum()), 'spikes', int(frames.sum()))


if __name__ == '__main__':
    main()
