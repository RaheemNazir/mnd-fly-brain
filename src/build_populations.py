"""Step 2: build the neuron populations each damage pattern acts on.

Inputs
  external/Drosophila_brain_model/Completeness_783.csv, Connectivity_783.parquet   (model neurons, wiring)
  data/annotations/neuron_annotations.tsv          (Schlegel et al. 2024 cell classes, positions)
  data/zenodo/proofread_connections_783.feather    (per-connection transmitter predictions)
  data/zenodo/per_neuron_neuropil_count_*.feather  (synapses per neuron per brain region)

Outputs (results/data/populations/)
  dopamine_neurons.csv, gaba_neurons.csv, mushroom_body_neurons.csv,
  mushroom_body_spread.csv, descending_motor_neurons.csv, neuron_table.csv
and work/neurons.npz (arrays aligned to the model's neuron index).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.feather as pf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'data' / 'populations'
OUT.mkdir(parents=True, exist_ok=True)
(ROOT / 'work').mkdir(exist_ok=True)
NT = ['gaba', 'ach', 'glut', 'oct', 'ser', 'da']


def main():
    comp = pd.read_csv(ROOT / 'external/Drosophila_brain_model/Completeness_783.csv', index_col=0)
    ids = comp.index.values.astype(np.int64)
    N = len(ids)
    id2i = pd.Series(np.arange(N), index=ids)
    print(f'model neurons: {N}')

    # ---- transmitter predictions per neuron (synapse-count weighted mean over its output connections)
    con = pf.read_table(ROOT / 'data/zenodo/proofread_connections_783.feather', memory_map=True).to_pandas()
    for k in NT:
        con[f'{k}_w'] = con[f'{k}_avg'] * con['syn_count']
    g = con.groupby('pre_pt_root_id')[[f'{k}_w' for k in NT] + ['syn_count']].sum()
    nt = pd.DataFrame({f'{k}_avg': g[f'{k}_w'] / g['syn_count'] for k in NT})
    nt['n_out_syn'] = g['syn_count']
    nt = nt.reindex(ids)
    nt_arr = nt[[f'{k}_avg' for k in NT]].values
    has_nt = ~np.isnan(nt_arr).any(1)
    top = np.full(N, 'none', dtype=object)
    top[has_nt] = np.array(NT)[np.nanargmax(nt_arr[has_nt], axis=1)]
    del con, g

    # ---- annotations
    a = pd.read_csv(ROOT / 'data/annotations/neuron_annotations.tsv', sep='\t', low_memory=False)
    a = a.drop_duplicates('root_id').set_index('root_id').reindex(ids)

    # ---- main brain region per neuron (region holding most of its input+output synapses)
    reg = []
    for k, col in (('pre', 'pre_pt_root_id'), ('post', 'post_pt_root_id')):
        t = pf.read_table(ROOT / f'data/zenodo/per_neuron_neuropil_count_{k}_783.feather', memory_map=True).to_pandas()
        t = t[t[col].isin(id2i.index)]
        reg.append(t.rename(columns={col: 'root_id'}))
    reg = pd.concat(reg).groupby(['root_id', 'neuropil'], observed=True)['count'].sum().reset_index()
    reg = reg.sort_values('count', ascending=False).drop_duplicates('root_id').set_index('root_id')
    region_lr = reg['neuropil'].reindex(ids).fillna('none').values.astype(str)
    region = np.array([r[:-2] if r.endswith(('_L', '_R')) else r for r in region_lr])

    # ---- populations
    cell_class = a['cell_class'].fillna('').values.astype(str)
    super_class = a['super_class'].fillna('').values.astype(str)
    cell_type = a['cell_type'].fillna('').values.astype(str)
    is_kc = cell_class == 'Kenyon_Cell'
    da_pred = top == 'da'
    gaba_pred = top == 'gaba'
    dan_annot = cell_class == 'DAN'
    desc = super_class == 'descending'
    motor = super_class == 'motor'

    print('\npredicted-dopamine neurons by super_class / cell_class:')
    print(pd.crosstab(super_class[da_pred], 'n').sort_values('n', ascending=False).head(10).to_string())
    print(pd.Series(cell_class[da_pred]).value_counts().head(12).to_string())
    print('\npredicted transmitter of Kenyon cells:', pd.Series(top[is_kc]).value_counts().to_dict())
    print('predicted transmitter of annotated DANs:', pd.Series(top[dan_annot]).value_counts().to_dict())

    # ---- spread order from the mushroom body: hop distance over the wiring (either direction)
    k = pd.read_parquet(ROOT / 'external/Drosophila_brain_model/Connectivity_783.parquet',
                        columns=['Presynaptic_Index', 'Postsynaptic_Index'])
    import scipy.sparse as sp
    pre, post = k['Presynaptic_Index'].values, k['Postsynaptic_Index'].values
    adj = sp.csr_matrix((np.ones(len(pre), dtype=np.int8), (pre, post)), shape=(N, N))
    adj = ((adj + adj.T) > 0).astype(np.int8).tocsr()
    hops = np.full(N, -1, dtype=np.int16)
    frontier = is_kc.copy()
    hops[frontier] = 0
    d = 0
    while frontier.any():
        d += 1
        nxt = (adj @ frontier.astype(np.int8)) > 0
        nxt &= hops < 0
        hops[nxt] = d
        frontier = nxt
    print('\nhops from Kenyon cells:', pd.Series(hops).value_counts().sort_index().to_dict())

    # Hop counts are too coarse (two steps from the mushroom body already reach half the brain), so the
    # spread ORDER uses a graded measure: a random walk with restart from the Kenyon cells over the
    # synapse-count-weighted wiring (personalised PageRank, the standard network-diffusion proximity),
    # divided by each neuron's total synapse count so that hubs are not favoured.
    kw = pd.read_parquet(ROOT / 'external/Drosophila_brain_model/Connectivity_783.parquet', columns=['Connectivity'])
    W = sp.csr_matrix((kw['Connectivity'].values.astype(np.float64), (pre, post)), shape=(N, N))
    W = (W + W.T).tocsr()
    strength = np.asarray(W.sum(1)).ravel()
    Pm = W.multiply(1.0 / np.maximum(strength, 1e-9)[:, None]).tocsr().T.tocsr()   # column-stochastic
    seed_vec = is_kc / is_kc.sum()
    ppr = seed_vec.copy()
    for _ in range(100):
        ppr = 0.15 * seed_vec + 0.85 * (Pm @ ppr)
    prox = np.where(strength > 0, ppr / np.maximum(strength, 1e-9), 0.0)
    # spread_q: 0 for Kenyon cells, then 0..1 by proximity rank (0 = reached first, 1 = reached last)
    spread_q = np.full(N, np.nan)
    spread_q[is_kc] = 0.0
    rest = np.flatnonzero(~is_kc & (strength > 0))
    rest = rest[np.argsort(-prox[rest], kind='stable')]
    spread_q[rest] = (np.arange(len(rest)) + 1) / len(rest)
    print('median hop count by spread decile:',
          [float(np.median(hops[rest[i * len(rest) // 10:(i + 1) * len(rest) // 10]])) for i in range(10)])
    print('regions reached first (first 10% of the spread):',
          pd.Series(region[rest[:len(rest) // 10]]).value_counts().head(8).to_dict())
    print('regions reached last (last 10%):',
          pd.Series(region[rest[-len(rest) // 10:]]).value_counts().head(8).to_dict())

    # ---- positions (annotation voxel coords -> micrometres; FlyWire voxels are 4 x 4 x 40 nm)
    pos = np.stack([a['pos_x'].values * 4e-3, a['pos_y'].values * 4e-3, a['pos_z'].values * 40e-3], 1)
    soma = np.stack([a['soma_x'].values * 4e-3, a['soma_y'].values * 4e-3, a['soma_z'].values * 40e-3], 1)

    tbl = pd.DataFrame({
        'flywire_id': ids, 'model_index': np.arange(N), 'super_class': super_class, 'cell_class': cell_class,
        'cell_type': cell_type, 'side': a['side'].fillna('').values, 'region': region, 'region_lr': region_lr,
        'top_nt_pred': top, 'annot_top_nt': a['top_nt'].fillna('').values,
        **{f'{k}_avg': nt[f'{k}_avg'].values.round(4) for k in NT},
        'hops_from_mushroom_body': hops, 'spread_order_0_first_1_last': np.round(spread_q, 5),
    })
    tbl.to_csv(OUT / 'neuron_table.csv', index=False)

    def save(name, mask, extra=()):
        cols = ['flywire_id', 'model_index', 'super_class', 'cell_class', 'cell_type', 'side', 'region', 'top_nt_pred', *extra]
        tbl.loc[mask, cols].to_csv(OUT / f'{name}.csv', index=False)
        print(f'{name:32s} {int(mask.sum()):7d} neurons')

    print('\n=== population counts ===')
    save('dopamine_neurons', da_pred, ['da_avg'])
    save('dopamine_neurons_annotated_DAN', dan_annot, ['da_avg'])
    save('gaba_neurons', gaba_pred, ['gaba_avg'])
    sens = super_class == 'sensory'
    save('dopamine_neurons_used_for_damage', da_pred & ~sens, ['da_avg'])
    save('gaba_neurons_used_for_damage', gaba_pred & ~sens, ['gaba_avg'])
    save('mushroom_body_neurons', is_kc)
    save('mushroom_body_spread', ~np.isnan(spread_q), ['hops_from_mushroom_body', 'spread_order_0_first_1_last'])
    save('descending_motor_neurons', desc | motor)
    print(f'  of which descending {int(desc.sum())}, motor {int(motor.sum())}')
    print('regions:', len(set(region)), 'merged;', len(set(region_lr)), 'left/right')

    np.savez_compressed(
        ROOT / 'work' / 'neurons.npz', ids=ids, region=region, region_lr=region_lr, top=top.astype(str),
        super_class=super_class, cell_class=cell_class, cell_type=cell_type, side=a['side'].fillna('').values.astype(str),
        is_kc=is_kc, da_pred=da_pred, gaba_pred=gaba_pred, dan_annot=dan_annot, desc=desc, motor=motor,
        hops=hops, spread_q=spread_q, pos=pos, soma=soma, nt=nt_arr.astype(np.float32))
    print('saved work/neurons.npz')


if __name__ == '__main__':
    sys.exit(main())
