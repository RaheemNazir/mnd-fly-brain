"""Reference runs of the ORIGINAL Shiu et al. Brian2 model (unmodified model.py).

Used for two things:
  1. Step 1 of the project: run the published model and check it against the paper.
  2. Ground truth for validating the GPU port in engine.py.

Usage:
  python brian_reference.py --stim sugar --rate 100 --version 783 --n-run 3 [--silence ID ...]
Writes work/brian_ref/<name>.npz with per-trial spike counts for every neuron.
"""
import argparse
import sys
from pathlib import Path
from time import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHIU = ROOT / 'external' / 'Drosophila_brain_model'
sys.path.insert(0, str(SHIU))
sys.path.insert(0, str(ROOT / 'src'))

import stimuli as S  # noqa: E402

FILES = {
    '630': ('2023_03_23_completeness_630_final.csv', '2023_03_23_connectivity_630_final.parquet'),
    '783': ('Completeness_783.csv', 'Connectivity_783.parquet'),
}
STIMS = {'sugar': S.SUGAR_R, 'bitter': S.BITTER, 'water': S.WATER, 'jon': S.JON_ALL}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stim', default='sugar')
    ap.add_argument('--rate', type=float, default=100.0)
    ap.add_argument('--version', default='783')
    ap.add_argument('--n-run', type=int, default=3)
    ap.add_argument('--silence', type=int, nargs='*', default=[])
    ap.add_argument('--target', default=None, help='brian2 codegen target (numpy/cython)')
    ap.add_argument('--stim-file', default=None, help='npy file of FlyWire IDs to stimulate (overrides --stim)')
    ap.add_argument('--silence-file', default=None, help='npy file of FlyWire IDs to silence')
    ap.add_argument('--t-run', type=float, default=1000.0, help='trial length in ms')
    ap.add_argument('--name', default=None)
    args = ap.parse_args()

    from brian2 import Hz, Network, prefs
    if args.target:
        prefs.codegen.target = args.target
    from brian2 import ms, mV
    from model import create_model, default_params, poi, silence

    params = dict(default_params)
    params['r_poi'] = args.rate * Hz
    comp, con = (SHIU / f for f in FILES[args.version])
    df_comp = pd.read_csv(comp, index_col=0)
    flyid2i = {f: i for i, f in enumerate(df_comp.index)}
    stim_ids = np.load(args.stim_file) if args.stim_file else STIMS[args.stim]
    exc = [flyid2i[f] for f in stim_ids if f in flyid2i]
    slnc = [flyid2i[f] for f in args.silence]
    big_slnc = np.array([flyid2i[f] for f in np.load(args.silence_file)]) if args.silence_file else None
    params['t_run'] = args.t_run * ms

    counts = []
    for trial in range(args.n_run):
        t0 = time()
        # exactly the body of Shiu's run_trial()
        neu, syn, spk_mon = create_model(comp, con, params)
        poi_inp, neu = poi(neu, exc, [], params)
        syn = silence(slnc, syn)
        if big_slnc is not None:
            # same effect as Shiu's silence() (outgoing weights = 0), done in one vectorised step
            wv = syn.w[:]
            wv[np.isin(np.asarray(syn.i[:]), big_slnc)] = 0 * mV
            syn.w[:] = wv
        net = Network(neu, syn, spk_mon, *poi_inp)
        net.run(duration=params['t_run'])
        c = np.bincount(np.asarray(spk_mon.i[:]), minlength=len(df_comp))
        counts.append(c)
        print(f'trial {trial + 1}/{args.n_run}: {c.sum()} spikes, {(c > 0).sum()} active neurons, '
              f'{time() - t0:.0f} s', flush=True)

    out = ROOT / 'work' / 'brian_ref'
    out.mkdir(parents=True, exist_ok=True)
    name = args.name or (f'{args.stim}_{int(args.rate)}Hz_v{args.version}' + ('_slnc' + '_'.join(map(str, args.silence)) if args.silence else ''))
    np.savez_compressed(out / f'{name}.npz', counts=np.array(counts), flywire_id=df_comp.index.values,
                        exc=np.array(exc), rate=args.rate)
    print('saved', out / f'{name}.npz')


if __name__ == '__main__':
    main()
