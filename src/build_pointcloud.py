"""Build the 3D point cloud used to draw the brain.

Each neuron is drawn as up to P points placed at real synapse locations of that neuron
(FlyWire v783 synapse table, Zenodo 10676866), so the cloud shows the true shape of the
neuropil. Neurons with no sampled synapse fall back to their annotated position.
Output: work/pointcloud.npz  (xyz in micrometres, neuron index per point)
"""
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.ipc as ipc

ROOT = Path(__file__).resolve().parents[1]
P = 8
FRAC = 0.06


def main():
    z = np.load(ROOT / 'work' / 'neurons.npz', allow_pickle=True)
    ids = z['ids']
    order = np.argsort(ids)
    sid = ids[order]
    rng = np.random.default_rng(0)
    mm = pa.memory_map(str(ROOT / 'data/synapses/flywire_synapses_783.feather'))
    f = ipc.open_file(mm)
    cols = ['pre_pt_root_id', 'post_pt_root_id', 'post_pt_position_x', 'post_pt_position_y', 'post_pt_position_z']
    ci = [f.schema.get_field_index(c) for c in cols]
    n_idx, xyz = [], []
    for b in range(f.num_record_batches):
        rb = f.get_batch(b)
        n = rb.num_rows
        take = np.flatnonzero(rng.random(n) < FRAC)
        if not len(take):
            continue
        arr = [rb.column(i).to_numpy(zero_copy_only=False)[take] for i in ci]
        pos = np.stack(arr[2:], 1).astype(np.float32) * 1e-3          # nm -> micrometres
        for root in (arr[0], arr[1]):
            j = np.searchsorted(sid, root)
            j[j >= len(sid)] = 0
            ok = sid[j] == root
            n_idx.append(order[j[ok]].astype(np.int32))
            xyz.append(pos[ok])
        if b % 400 == 0:
            print(f'batch {b}/{f.num_record_batches}', flush=True)
    n_idx = np.concatenate(n_idx)
    xyz = np.concatenate(xyz)
    print('sampled synapse points:', len(n_idx))
    # keep at most P random points per neuron
    perm = rng.permutation(len(n_idx))
    n_idx, xyz = n_idx[perm], xyz[perm]
    o = np.argsort(n_idx, kind='stable')
    n_idx, xyz = n_idx[o], xyz[o]
    start = np.searchsorted(n_idx, np.arange(len(ids)))
    rank = np.arange(len(n_idx)) - start[n_idx]
    keep = rank < P
    n_idx, xyz = n_idx[keep], xyz[keep]
    have = np.zeros(len(ids), bool)
    have[n_idx] = True
    # fallback: annotated position (already micrometres)
    miss = np.flatnonzero(~have & ~np.isnan(z['pos']).any(1))
    n_idx = np.concatenate([n_idx, miss.astype(np.int32)])
    xyz = np.concatenate([xyz, z['pos'][miss].astype(np.float32)])
    print(f'points {len(n_idx)}; neurons with synapse points {have.sum()}, fallback {len(miss)}, '
          f'no position {len(ids) - have.sum() - len(miss)}')
    print('extent (um):', xyz.min(0).round(0), xyz.max(0).round(0))
    np.savez_compressed(ROOT / 'work' / 'pointcloud.npz', xyz=xyz, neuron=n_idx)


if __name__ == '__main__':
    sys.exit(main())
