"""Brain runs that drive the fly body: healthy brain versus MND-type damage rising 0 to 100%.

Two tests, both using stimuli that are already in the fixed panel:

  walk   'All senses at once' is switched on. For each damage level the brain runs for SEG_MS.
         What leaves the brain is counted per side: spikes of the descending neurons (the cells
         whose axons run down the neck to the leg circuits), left and right, in 20 ms frames.
  sugar  'Sugar on the tongue' (the experiment the model was validated on in Shiu et al. 2024).
         Spikes of the proboscis motor neuron MN9 are counted (every MN9 cell present in this map version).

The same neurons are silenced as in the video data (damage order seed 0, nested: the 20% set
contains the 10% set). A healthy brain is run alongside every segment, with its own input noise.

How these numbers move the body is a SIMPLE RULE THAT WE SET (see drive_rule.py). The
wiring map stops at the neck, so nothing here is measured leg-control biology.

Output: work/body/drive.npz, results/data/body_drive_by_level.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import stimuli as S  # noqa: E402
from damage import Damage  # noqa: E402
from engine import FlyBrain  # noqa: E402
from panel import stim_vectors  # noqa: E402

LEVELS = [round(0.1 * i, 1) for i in range(0, 11)]
SEG_MS, SUGAR_MS, FRAME_MS, SEED = 1200.0, 1000.0, 20.0, 0


def main():
    out = ROOT / 'work' / 'body'
    out.mkdir(parents=True, exist_ok=True)
    fb = FlyBrain('783')
    dmg = Damage()
    z = dmg.z
    sv = stim_vectors(fb, z)
    nL = len(LEVELS)
    alive = np.stack([dmg.alive('motor', lv, SEED) for lv in LEVELS])            # (11, N)
    all_alive = np.ones_like(alive)
    A = torch.from_numpy(np.concatenate([alive, all_alive])).to(fb.device)      # damaged rows, then healthy rows

    dn_l = np.flatnonzero(z['desc'] & (z['side'] == 'left'))
    dn_r = np.flatnonzero(z['desc'] & (z['side'] == 'right'))
    mn9 = fb.idx([S.MN9_LEFT, S.MN9_RIGHT])

    print('walk test: all senses,', SEG_MS, 'ms per level', flush=True)
    res = fb.run(np.tile(sv['all_senses'], (2 * nL, 1)), alive=A, t_run_ms=SEG_MS, seed=777, frame_ms=FRAME_MS)
    fw = res['frames'].transpose(1, 0, 2)                                        # (22, frames, N)
    print('sugar test:', SUGAR_MS, 'ms per level', flush=True)
    res = fb.run(np.tile(sv['taste_sugar'], (2 * nL, 1)), alive=A, t_run_ms=SUGAR_MS, seed=778, frame_ms=FRAME_MS)
    fs = res['frames'].transpose(1, 0, 2)

    # skip the first 100 ms of each run (the network is still filling up from rest)
    skip = int(100 / FRAME_MS)
    cnt = lambda f, idx: f[:, :, idx].astype(np.int32).sum(2)                    # (rows, frames)
    wl, wr = cnt(fw, dn_l), cnt(fw, dn_r)
    h_l, h_r = wl[nL:, skip:].mean(), wr[nL:, skip:].mean()
    m9 = cnt(fs, mn9)
    h_m9 = m9[nL:, skip:].mean()
    outn = np.flatnonzero(z['desc'] | z['motor'])
    inside = np.ones(fb.N, bool)
    inside[outn] = False
    inside &= z['super_class'] != 'sensory'
    tot_in = fw[:, skip:][:, :, inside].astype(np.int64).sum((1, 2))

    np.savez_compressed(out / 'drive.npz', levels=np.array(LEVELS), frame_ms=FRAME_MS, alive=alive,
                        walk_frames=fw, sugar_frames=fs, dn_left=dn_l, dn_right=dn_r, mn9=mn9,
                        walk_l=wl, walk_r=wr, healthy_l=h_l, healthy_r=h_r, mn9_counts=m9, healthy_mn9=h_m9)
    rows = []
    for i, lv in enumerate(LEVELS):
        rows.append({
            'damage_level': lv,
            'output_neurons_silenced': int((~alive[i]).sum()),
            'left_output_vs_healthy': round(float(wl[i, skip:].mean() / h_l), 3),
            'right_output_vs_healthy': round(float(wr[i, skip:].mean() / h_r), 3),
            'inside_activity_vs_healthy': round(float(tot_in[i] / tot_in[nL:].mean()), 3),
            'mn9_cells_alive': int(alive[i, mn9].sum()), 'mn9_cells_in_map': int(len(mn9)),
            'mn9_rate_hz': round(float(m9[i, skip:].mean() / len(mn9) / (FRAME_MS / 1000)), 1),
            'mn9_vs_healthy': round(float(m9[i, skip:].mean() / h_m9), 3),
        })
        print(rows[-1], flush=True)
    print('healthy: left DN spikes/frame', round(float(h_l), 1), 'right', round(float(h_r), 1),
          'MN9 Hz', round(float(h_m9 / len(mn9) / (FRAME_MS / 1000)), 1), 'MN9 cells found', len(mn9))
    d = ROOT / 'results' / 'data'
    with open(d / 'body_drive_by_level.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print('saved', out / 'drive.npz')


if __name__ == '__main__':
    main()
