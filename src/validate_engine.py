"""Check the GPU engine against the original Brian2 model.

Test A (exact): a random 300-neuron network with excitation, inhibition, loops and
  12 Poisson-driven neurons is run in Brian2 using Shiu's own create_model()/poi().
  The same input kicks are replayed in the GPU engine. Every spike of every neuron
  must land on the same 0.1 ms time step.
Test B (statistical): whole-brain runs, Brian2 reference files in work/brian_ref/
  versus the GPU engine with the same stimulus and damage. Different random numbers,
  so we compare firing rates, not spike times.

Writes results/data/engine_validation.csv and prints a summary.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'external' / 'Drosophila_brain_model'))
from engine import FlyBrain  # noqa: E402

TINY = ROOT / 'work' / 'tiny'


def test_a(n=300, n_con=6000, n_poi=12, t_ms=500, seed_=7):
    from brian2 import Hz, Network, StateMonitor, ms, prefs, seed
    from model import create_model, default_params, poi
    prefs.codegen.target = 'numpy'
    TINY.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed_)
    pre = rng.integers(0, n, n_con)
    post = rng.integers(0, n, n_con)
    cnt = rng.integers(1, 40, n_con)
    sign = np.where(rng.random(n) < 0.35, -1, 1)[pre]          # 35% inhibitory neurons
    ids = np.arange(n) + 1000
    pd.DataFrame({'Completed': 1}, index=ids).to_csv(TINY / 'compA.csv')
    pd.DataFrame({'Presynaptic_ID': ids[pre], 'Postsynaptic_ID': ids[post], 'Presynaptic_Index': pre,
                  'Postsynaptic_Index': post, 'Connectivity': cnt, 'Excitatory': sign,
                  'Excitatory x Connectivity': cnt * sign}).to_parquet(TINY / 'conA.parquet')
    params = dict(default_params)
    params['r_poi'] = 200 * Hz
    seed(seed_)
    neu, syn, spk = create_model(TINY / 'compA.csv', TINY / 'conA.parquet', params)
    exc = list(range(n_poi))
    pin, neu = poi(neu, exc, [], params)
    net = Network(neu, syn, spk, *pin)
    net.run(t_ms * ms)
    st = np.round(np.asarray(spk.t / ms) / 0.1).astype(int)
    si = np.asarray(spk.i)

    fb = FlyBrain(paths=(TINY / 'compA.csv', TINY / 'conA.parquet'), device='cpu')
    # every spike of a Poisson-driven neuron in Brian2 is one kick that landed one step earlier
    fk = {}
    for s, i in zip(st, si):
        if i < n_poi:
            fk.setdefault(int(s) - 1, []).append(int(i))
    fk = {k: torch.tensor(v) for k, v in fk.items()}
    stim = np.zeros((1, n), np.float32)
    stim[0, :n_poi] = 1e-9                                      # marks them as Poisson targets, no random kicks
    out = fb.run(stim, t_run_ms=t_ms, forced_kicks=fk, record_events=True)
    mine = sorted(zip(out['ev_step'].tolist(), out['ev_neuron'].tolist()))
    ref = sorted(zip(st.tolist(), si.tolist()))
    n_active = len(set(si.tolist()))
    ok = mine == ref
    print(f'Test A  Brian2 spikes {len(ref)}, GPU-engine spikes {len(mine)}, active neurons {n_active}/{n}, '
          f'inhibitory synapses {(sign < 0).mean():.0%}: {"EXACT MATCH on every spike" if ok else "MISMATCH"}')
    return dict(test='A_exact_300_neurons', brian_spikes=len(ref), engine_spikes=len(mine), match=bool(ok))


def test_b():
    import stimuli as S
    z = np.load(ROOT / 'work' / 'neurons.npz', allow_pickle=True)
    fb = FlyBrain('783')
    rows = []
    cases = {
        'sugar_100Hz_v783': dict(stim=fb.stim_vector(S.SUGAR_R, 100.0), t=1000, silence=None),
        'sugar_100Hz_CB0246': dict(stim=fb.stim_vector(S.SUGAR_R, 100.0), t=1000,
                                   silence=fb.idx([720575940632602532])),
        'vinegar_100Hz_300ms': dict(stim=None, t=300, silence=None),
        'sugar_100Hz_gaba100_300ms': dict(stim=fb.stim_vector(S.SUGAR_R, 100.0), t=300,
                                          silence=np.flatnonzero(z['gaba_pred'])),
    }
    v = np.zeros(fb.N, np.float32)
    v[np.isin(z['cell_type'], ['ORN_DM1', 'ORN_DM4', 'ORN_VM2'])] = 100.0
    cases['vinegar_100Hz_300ms']['stim'] = v
    for name, c in cases.items():
        f = ROOT / 'work' / 'brian_ref' / f'{name}.npz'
        if not f.exists():
            print(f'Test B  {name}: no Brian2 reference file yet, skipped')
            continue
        bc = np.load(f)['counts'].astype(float) / (c['t'] / 1000.0)
        B = 16
        alive = None
        if c['silence'] is not None:
            alive = torch.ones((B, fb.N), dtype=torch.bool, device=fb.device)
            alive[:, torch.from_numpy(c['silence']).to(fb.device)] = False
        gc = fb.run(c['stim'], B=B, t_run_ms=c['t'], alive=alive, seed=99)['counts'].astype(float) / (c['t'] / 1000.0)
        if c['silence'] is not None:
            bc[:, c['silence']] = 0     # Brian2 still lets a "silenced" neuron spike; only its output is cut
        bm, gm = bc.mean(0), gc.mean(0)
        m = (bm > 0) | (gm > 0)
        r = np.corrcoef(bm[m], gm[m])[0, 1]
        mn9 = fb.id2i[S.MN9_LEFT]
        row = dict(test=f'B_{name}', brian_trials=len(bc), engine_trials=B,
                   brian_spikes_per_s=bc.sum(1).mean(), engine_spikes_per_s=gc.sum(1).mean(),
                   engine_spikes_sd=gc.sum(1).std(), brian_active=int((bc > 0).sum(1).mean()),
                   engine_active=int((gc > 0).sum(1).mean()), rate_correlation=r,
                   brian_MN9_hz=bm[mn9], engine_MN9_hz=gm[mn9])
        rows.append(row)
        print(f'Test B  {name}: spikes/s Brian2 {row["brian_spikes_per_s"]:,.0f} vs engine {row["engine_spikes_per_s"]:,.0f} '
              f'(sd {row["engine_spikes_sd"]:,.0f}); active neurons {row["brian_active"]} vs {row["engine_active"]}; '
              f'rate correlation r = {r:.4f}; MN9 {bm[mn9]:.1f} vs {gm[mn9]:.1f} Hz')
    return rows


if __name__ == '__main__':
    rows = [test_a()]
    if '--tiny-only' not in sys.argv:
        rows += test_b()
        out = ROOT / 'results' / 'data'
        out.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out / 'engine_validation.csv', index=False)
        print('saved results/data/engine_validation.csv')
