"""Step 3: run every damage pattern at every damage level with the same stimulus panel.

For each (pattern, level, damage seed, stimulus) one 1-second trial is simulated.
Healthy brains get extra trials (they are the baseline and the decoder's training set).
Results go to work/sweep/batch_XXXX.npz (spike counts for every neuron in every trial) and
work/sweep/conditions.csv. Safe to stop and restart: finished batches are skipped.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from damage import CONTROLS, PATTERNS, Damage  # noqa: E402
from engine import FlyBrain  # noqa: E402
from panel import STIMS, stim_vectors  # noqa: E402

LEVELS = [round(0.1 * i, 1) for i in range(1, 11)]


def build_conditions(n_seeds, n_healthy, levels=None, patterns=None):
    levels = levels or LEVELS
    patterns = patterns or (PATTERNS + CONTROLS)
    rows = []
    for s in STIMS:
        for t in range(n_healthy):
            rows.append(('healthy', 0.0, t, s))
    for p in patterns:
        for lv in levels:
            for seed in range(n_seeds):
                for s in STIMS:
                    rows.append((p, lv, seed, s))
    df = pd.DataFrame(rows, columns=['pattern', 'level', 'seed', 'stim'])
    # keep synapse-weakening runs together (they need the per-synapse health path)
    df['uses_health'] = df.pattern.isin(['synapse', 'rand_synapse'])
    df = df.sort_values(['uses_health', 'pattern', 'level', 'seed'], kind='stable').reset_index(drop=True)
    df['cond_id'] = np.arange(len(df))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--healthy', type=int, default=30)
    ap.add_argument('--limit', type=int, default=0, help='only run this many batches (timing test)')
    ap.add_argument('--out', default='sweep')
    ap.add_argument('--w-syn', type=float, default=None)
    ap.add_argument('--levels', type=float, nargs='*', default=None)
    ap.add_argument('--patterns', nargs='*', default=None)
    args = ap.parse_args()

    out = ROOT / 'work' / args.out
    out.mkdir(parents=True, exist_ok=True)
    fb = FlyBrain('783')
    dmg = Damage()
    z = dmg.z
    sv = stim_vectors(fb, z)
    cond = build_conditions(args.seeds, args.healthy, args.levels, args.patterns)
    cond.to_csv(out / 'conditions.csv', index=False)
    n_batches = int(np.ceil(len(cond) / args.batch))
    print(f'{len(cond)} trials in {n_batches} batches of {args.batch}; populations {dmg.describe()}', flush=True)

    done = 0
    t_start = time.time()
    for bi in range(n_batches):
        f = out / f'batch_{bi:04d}.npz'
        if f.exists():
            continue
        if args.limit and done >= args.limit:
            break
        c = cond.iloc[bi * args.batch:(bi + 1) * args.batch]
        B = len(c)
        stim = np.stack([sv[s] for s in c.stim])
        alive = np.stack([dmg.alive(p, lv, sd) for p, lv, sd in zip(c.pattern, c.level, c.seed)])
        health = None
        if c.uses_health.any():
            health = torch.from_numpy(np.stack(
                [dmg.syn_health(p, lv, sd) for p, lv, sd in zip(c.pattern, c.level, c.seed)])).to(fb.device)
        t0 = time.time()
        res = fb.run(stim, alive=torch.from_numpy(alive).to(fb.device), syn_health=health,
                     seed=10_000 + bi, bin_ms=10.0, w_syn=args.w_syn)
        counts = sp.csr_matrix(res['counts'].astype(np.uint16))
        np.savez_compressed(f, data=counts.data, indices=counts.indices, indptr=counts.indptr,
                            shape=counts.shape, binned=res['binned'].T.astype(np.uint32),
                            cond_id=c.cond_id.values)
        done += 1
        el = time.time() - t0
        print(f'batch {bi + 1}/{n_batches}  {B} trials  {el:.0f} s  spikes/trial {res["counts"].sum() / B:,.0f}  '
              f'[{c.pattern.iloc[0]} {c.level.iloc[0]} .. {c.pattern.iloc[-1]} {c.level.iloc[-1]}]  '
              f'elapsed {(time.time() - t_start) / 60:.1f} min', flush=True)
    print('sweep complete' if not args.limit else 'limit reached', flush=True)


if __name__ == '__main__':
    main()
