"""Step 4: measure what breaks.

Reads work/sweep/ and writes CSV tables to results/data/:
  network_activity.csv        total activity per pattern x level x stimulus
  activity_by_region.csv      pattern x level x region (x stimulus) = activity ratio vs healthy
  region_failure_order.csv    first damage level at which each region fails / runs away
  decoding_accuracy.csv       can the brain's output still tell the stimuli apart?
  behaviour_readouts.csv      named output neurons from Shiu et al. (feeding, grooming)
  timecourse.csv              population activity in 10 ms bins (runaway check)
  spike_counts/<pattern>.csv.gz   mean spike count per neuron per condition (non-zero rows)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import stimuli as S  # noqa: E402
from damage import CONTROLS, PATTERNS, Damage  # noqa: E402
from engine import FlyBrain  # noqa: E402
from panel import STIMS, stim_vectors  # noqa: E402

LOST, GAINED = 0.5, 3.0          # lost >50% of baseline; gained >200% of baseline (3x)
MIN_BASE = 20.0                  # spikes/s pooled over stimuli for a region to count as "active when healthy"
RECRUIT = 100.0                  # spikes/s for a normally quiet region to count as recruited

REGION_NAME = {
    'ME': 'medulla (vision)', 'LO': 'lobula (vision)', 'LOP': 'lobula plate (motion vision)', 'LA': 'lamina (vision)',
    'GNG': 'gnathal ganglia (taste, feeding, motor output)', 'AVLP': 'anterior ventrolateral protocerebrum',
    'SMP': 'superior medial protocerebrum', 'MB_ML': 'mushroom body medial lobe (memory)',
    'SLP': 'superior lateral protocerebrum', 'AL': 'antennal lobe (smell)', 'FB': 'fan-shaped body (navigation)',
    'LH': 'lateral horn (innate smell)', 'PLP': 'posterior lateral protocerebrum',
    'PVLP': 'posterior ventrolateral protocerebrum', 'IPS': 'inferior posterior slope (steering)',
    'SPS': 'superior posterior slope (steering)', 'MB_CA': 'mushroom body calyx (memory input)',
    'SAD': 'saddle (antennal touch, hearing)', 'CRE': 'crepine', 'LAL': 'lateral accessory lobe (steering)',
    'AOTU': 'anterior optic tubercle', 'ICL': 'inferior clamp', 'AMMC': 'antennal mechanosensory and motor centre',
    'PRW': 'prow (taste, feeding)', 'VES': 'vest', 'EB': 'ellipsoid body (heading)', 'SIP': 'superior intermediate protocerebrum',
    'WED': 'wedge', 'SCL': 'superior clamp', 'OCG': 'ocellar ganglion', 'IB': 'inferior bridge', 'FLA': 'flange',
    'NO': 'noduli', 'MB_VL': 'mushroom body vertical lobe (memory)', 'PB': 'protocerebral bridge', 'GOR': 'gorget',
    'ATL': 'antler', 'MB_PED': 'mushroom body pedunculus', 'BU': 'bulb', 'GA': 'gall', 'AME': 'accessory medulla',
    'EPA': 'epaulette', 'CAN': 'cantle', 'None': 'unassigned', 'none': 'unassigned',
}


def load_sweep(d):
    cond = pd.read_csv(d / 'conditions.csv')
    mats, ids, binned = [], [], []
    for f in sorted(d.glob('batch_*.npz')):
        z = np.load(f)
        mats.append(sp.csr_matrix((z['data'], z['indices'], z['indptr']), shape=tuple(z['shape'])))
        ids.append(z['cond_id'])
        binned.append(z['binned'])
    ids = np.concatenate(ids)
    M = sp.vstack(mats).tocsr().astype(np.float32)
    cond = cond.set_index('cond_id').loc[ids].reset_index()
    return cond, M, np.concatenate(binned)


def main(sweep='sweep', out_name='data'):
    d = ROOT / 'work' / sweep
    out = ROOT / 'results' / out_name
    (out / 'spike_counts').mkdir(parents=True, exist_ok=True)
    cond, M, binned = load_sweep(d)
    print(f'{len(cond)} trials loaded; patterns: {cond.pattern.value_counts().to_dict()}')
    dmg = Damage()
    z = dmg.z
    fb = FlyBrain('783', device='cpu')
    sv = stim_vectors(fb, z)
    N = fb.N
    region = z['region'].astype(str)
    regions = sorted(set(region) - {'None', 'none'})
    r_idx = {r: i for i, r in enumerate(regions)}
    # neuron -> region indicator (N x R); stimulated sensory neurons are excluded per stimulus below
    reg_of = np.array([r_idx.get(r, -1) for r in region])
    out_neurons = np.flatnonzero(z['desc'] | z['motor'])
    n_full = cond[cond.pattern != 'healthy'].groupby('pattern').size()
    patterns = [p for p in PATTERNS + CONTROLS if n_full.get(p, 0) == n_full.max()]     # complete patterns only
    cond_keep = cond.pattern.isin(['healthy'] + patterns).values
    cond, M, binned = cond[cond_keep].reset_index(drop=True), M[np.flatnonzero(cond_keep)], binned[cond_keep]

    # ---------- per-trial summaries
    stim_mask = {s: sv[s] > 0 for s in STIMS}
    trial_total = np.asarray(M.sum(1)).ravel()
    R = len(regions)
    trial_region = np.zeros((len(cond), R), dtype=np.float32)
    trial_resp = np.zeros(len(cond), dtype=np.float32)
    for s in STIMS:
        rows = np.flatnonzero(cond.stim.values == s)
        if not len(rows):
            continue
        keep = (~stim_mask[s]) & (reg_of >= 0)
        P = sp.csr_matrix((np.ones(keep.sum(), np.float32), (np.flatnonzero(keep), reg_of[keep])), shape=(N, R))
        trial_region[rows] = (M[rows] @ P).toarray()
        ns = sp.csr_matrix((np.ones((~stim_mask[s]).sum(), np.float32),
                            (np.flatnonzero(~stim_mask[s]), np.zeros((~stim_mask[s]).sum(), int))), shape=(N, 1))
        trial_resp[rows] = (M[rows] @ ns).toarray().ravel()
    cond['total_spikes_per_s'] = trial_total
    cond['response_spikes_per_s'] = trial_resp          # excludes the directly stimulated sensory neurons
    cond['active_neurons'] = np.diff(M.indptr)

    # ---------- network activity
    healthy = cond[cond.pattern == 'healthy']
    base_resp = healthy.groupby('stim').response_spikes_per_s.mean()
    g = cond.groupby(['pattern', 'level', 'stim'])
    net = g.agg(trials=('seed', 'size'), total_spikes_per_s=('total_spikes_per_s', 'mean'),
                response_spikes_per_s=('response_spikes_per_s', 'mean'),
                response_sd=('response_spikes_per_s', 'std'), active_neurons=('active_neurons', 'mean')).reset_index()
    net['healthy_response_spikes_per_s'] = net.stim.map(base_resp)
    net['activity_ratio'] = net.response_spikes_per_s / net.healthy_response_spikes_per_s
    # one number per pattern and level: geometric mean of the per-stimulus ratios (each sense counts equally),
    # plus the smallest and largest per-stimulus ratio so the spread is visible
    pooled = net.groupby(['pattern', 'level']).activity_ratio.agg(
        activity_ratio=lambda x: float(np.exp(np.log(np.clip(x, 1e-4, None)).mean())),
        min_ratio='min', max_ratio='max').reset_index()
    net.round(4).to_csv(out / 'network_activity.csv', index=False)
    pooled.round(4).to_csv(out / 'network_activity_pooled.csv', index=False)

    # ---------- activity by region
    rows = []
    base_reg = {s: trial_region[(cond.pattern == 'healthy').values & (cond.stim == s).values].mean(0) for s in STIMS}
    level_region = {}     # (pattern, level, stimulus) -> (R,) mean spikes/s per region
    for (p, lv), cg in cond.groupby(['pattern', 'level']):
        for s in STIMS:
            a, b = trial_region[cg.index[cg.stim == s]].mean(0), base_reg[s]
            level_region[(p, lv, s)] = a
            for r in regions:
                i = r_idx[r]
                rows.append((p, lv, s, r, REGION_NAME.get(r, r), a[i], b[i], a[i] / b[i] if b[i] > 0 else np.nan))
    reg_df = pd.DataFrame(rows, columns=['pattern', 'damage_level', 'stimulus', 'region', 'region_name',
                                         'spikes_per_s', 'healthy_spikes_per_s', 'activity_ratio'])
    reg_df.round(4).to_csv(out / 'activity_by_region.csv', index=False)

    # ---------- failure order, per stimulus ('all_senses' is the headline: it drives the most regions)
    fo = []
    lv_all = sorted(cond.level[cond.pattern != 'healthy'].unique())
    for p in patterns:
        for s in STIMS:
            b = base_reg[s]
            for r in regions:
                i = r_idx[r]
                acts = [level_region[(p, lv, s)][i] for lv in lv_all]
                active = b[i] >= MIN_BASE
                ratios = [a / b[i] if b[i] > 0 else np.nan for a in acts]
                first_lost = next((lv for lv, x in zip(lv_all, ratios) if active and x < LOST), np.nan)
                first_gain = next((lv for lv, x in zip(lv_all, ratios) if active and x > GAINED), np.nan)
                first_recr = next((lv for lv, a in zip(lv_all, acts) if (not active) and a >= RECRUIT), np.nan)
                fo.append((p, s, r, REGION_NAME.get(r, r), b[i], bool(active), first_lost, first_gain, first_recr,
                           *np.round(ratios, 3)))
    fo = pd.DataFrame(fo, columns=['pattern', 'stimulus', 'region', 'region_name', 'healthy_spikes_per_s',
                                   'active_when_healthy', 'first_level_lost_50pct', 'first_level_gained_200pct',
                                   'first_level_recruited', *[f'ratio_at_{int(round(l * 100))}' for l in lv_all]])
    fo.to_csv(out / 'region_failure_order.csv', index=False)

    # ---------- decoding accuracy: nearest-centroid on the brain's output neurons
    X = np.sqrt(M[:, out_neurons].toarray())
    y = cond.stim.map({s: i for i, s in enumerate(STIMS)}).values
    h = (cond.pattern == 'healthy').values
    seeds = cond.seed.values
    n_h = cond.seed[h].max() + 1
    train = h & (seeds < n_h // 2)
    test_h = h & (seeds >= n_h // 2)
    cent = np.stack([X[train & (y == k)].mean(0) for k in range(len(STIMS))])

    def predict(Xs):
        d2 = ((Xs[:, None, :] - cent[None]) ** 2).sum(-1)
        return d2.argmin(1)

    pred = predict(X)
    cond['decoded'] = [STIMS[i] for i in pred]
    cond['correct'] = pred == y
    acc = [('healthy', 0.0, 'ALL', cond.correct[test_h].mean(), int(test_h.sum()))]
    for s in STIMS:
        m = test_h & (cond.stim == s).values
        acc.append(('healthy', 0.0, s, cond.correct[m].mean(), int(m.sum())))
    for (p, lv), cg in cond[~h].groupby(['pattern', 'level']):
        acc.append((p, lv, 'ALL', cg.correct.mean(), len(cg)))
        for s, sg in cg.groupby('stim'):
            acc.append((p, lv, s, sg.correct.mean(), len(sg)))
    acc = pd.DataFrame(acc, columns=['pattern', 'damage_level', 'stimulus', 'accuracy', 'n_trials'])
    acc['chance'] = 1.0 / len(STIMS)
    acc.round(4).to_csv(out / 'decoding_accuracy.csv', index=False)

    # ---------- the same test with other readers, to separate "weaker" from "scrambled" and "inside" from "output"
    #   fixed reader  : nearest healthy centroid (a downstream circuit tuned to the healthy brain)
    #   pattern only  : cosine similarity, so a response that is weaker but has the same shape still counts
    #   inside        : read from central neurons (not sensory, not output) instead of the output neurons
    sensory = z['super_class'] == 'sensory'
    inside = np.ones(N, bool)
    inside[out_neurons] = False
    inside &= ~sensory
    inside &= np.asarray(M[np.flatnonzero(train)].sum(0)).ravel() > 0        # active in healthy training trials
    var = []
    for where, cols in (('output neurons', out_neurons), ('inside the brain', np.flatnonzero(inside))):
        Xw = np.sqrt(M[:, cols].toarray().astype(np.float32))
        cw = np.stack([Xw[train & (y == k)].mean(0) for k in range(len(STIMS))])
        d2 = (Xw ** 2).sum(1)[:, None] - 2 * Xw @ cw.T + (cw ** 2).sum(1)[None]
        nx = np.linalg.norm(Xw, axis=1)
        cs = (Xw @ cw.T) / (np.maximum(nx, 1e-9)[:, None] * np.linalg.norm(cw, axis=1)[None])
        for reader, pr in (('fixed reader', d2.argmin(1)), ('pattern only', np.where(nx > 0, cs.argmax(1), -1))):
            ok = pr == y
            var.append((where, reader, 'healthy', 0.0, ok[test_h].mean(), int(test_h.sum()), len(cols)))
            for (p, lv), cg in cond[~h].groupby(['pattern', 'level']):
                var.append((where, reader, p, lv, ok[cg.index].mean(), len(cg), len(cols)))
        del Xw
    var = pd.DataFrame(var, columns=['read_from', 'reader', 'pattern', 'damage_level', 'accuracy', 'n_trials', 'n_neurons_read'])
    var.round(4).to_csv(out / 'decoding_accuracy_variants.csv', index=False)
    print('\nRead-out accuracy with other readers:')
    print(var[var.pattern.isin(PATTERNS)].pivot_table(index=['read_from', 'reader', 'damage_level'], columns='pattern',
                                                     values='accuracy').round(2).to_string())

    # ---------- response fidelity: does the damaged brain respond like the healthy one?
    fid = []
    hm = {s: np.asarray(M[np.flatnonzero(h & (cond.stim == s).values)].mean(0)).ravel() for s in STIMS}
    for (p, lv), cg in cond[~h].groupby(['pattern', 'level']):
        for s in STIMS:
            dm = np.asarray(M[cg.index[cg.stim == s]].mean(0)).ravel()
            keep = ~stim_mask[s] & ((dm > 0) | (hm[s] > 0))
            r = np.corrcoef(dm[keep], hm[s][keep])[0, 1] if keep.sum() > 2 and dm[keep].std() > 0 else 0.0
            fid.append((p, lv, s, r))
    fid = pd.DataFrame(fid, columns=['pattern', 'damage_level', 'stimulus', 'rate_correlation_with_healthy'])
    fid.round(4).to_csv(out / 'response_fidelity.csv', index=False)

    # ---------- named behaviour readouts (Shiu et al. 2024)
    named = {'feeding_MN9 (sugar)': ('taste_sugar', fb.idx([S.MN9_LEFT, S.MN9_RIGHT])),
             'grooming_aDN1_aDN2 (touch)': ('touch', fb.idx([S.ADN1, S.ADN2_L])),
             'grooming_aBN1 (touch)': ('touch', fb.idx([S.ABN1]))}
    beh = []
    for name, (s, idx) in named.items():
        sub = cond[cond.stim == s]
        r = np.asarray(M[sub.index][:, idx].mean(1)).ravel()
        t = sub.assign(rate_hz=r).groupby(['pattern', 'level']).rate_hz.agg(['mean', 'std', 'size']).reset_index()
        t.insert(0, 'readout', name)
        t['healthy_hz'] = t.loc[t.pattern == 'healthy', 'mean'].values[0]
        t['ratio'] = t['mean'] / t['healthy_hz']
        beh.append(t)
    beh = pd.concat(beh).rename(columns={'mean': 'rate_hz', 'std': 'rate_sd', 'size': 'trials'})
    beh.round(4).to_csv(out / 'behaviour_readouts.csv', index=False)

    # ---------- time course (10 ms bins), mean over trials
    tc = []
    for (p, lv, s), cg in cond.groupby(['pattern', 'level', 'stim']):
        m = binned[cg.index].mean(0)
        tc.append(pd.DataFrame({'pattern': p, 'damage_level': lv, 'stimulus': s,
                                't_ms': np.arange(len(m)) * 10, 'spikes_per_10ms': m.round(1)}))
    pd.concat(tc).to_csv(out / 'timecourse.csv', index=False)

    # ---------- raw spike counts per neuron (mean over trials of a condition; non-zero rows only)
    ids = fb.ids
    for p in ['healthy'] + patterns:
        parts = []
        for (lv, s), cg in cond[cond.pattern == p].groupby(['level', 'stim']):
            m = np.asarray(M[cg.index].mean(0)).ravel()
            nzi = np.flatnonzero(m)
            parts.append(pd.DataFrame({'damage_level': lv, 'stimulus': s, 'flywire_id': ids[nzi],
                                       'region': region[nzi], 'mean_spikes_per_s': m[nzi].round(2), 'trials': len(cg)}))
        pd.concat(parts).to_csv(out / 'spike_counts' / f'{p}.csv.gz', index=False, compression='gzip')

    cond.drop(columns=['uses_health']).to_csv(out / 'trials.csv', index=False)

    # ---------- console summary
    print('\nHealthy decoding accuracy (held-out trials):', round(float(cond.correct[test_h].mean()), 3))
    piv = acc[acc.stimulus == 'ALL'].pivot(index='damage_level', columns='pattern', values='accuracy')
    print('\nDecoding accuracy by damage level:\n', piv.round(2).to_string())
    piv = pooled.pivot(index='level', columns='pattern', values='activity_ratio')
    print('\nNetwork response (ratio to healthy), geometric mean over stimuli:\n', piv.round(2).to_string())
    piv = net[net.stim == 'all_senses'].pivot(index='level', columns='pattern', values='activity_ratio')
    print('\nNetwork response (ratio to healthy), all-senses stimulus:\n', piv.round(2).to_string())
    for p in patterns:
        t = fo[(fo.pattern == p) & (fo.stimulus == 'all_senses')]
        lost = t.dropna(subset=['first_level_lost_50pct']).sort_values('first_level_lost_50pct')
        gain = t.dropna(subset=['first_level_gained_200pct']).sort_values('first_level_gained_200pct')
        recr = t.dropna(subset=['first_level_recruited']).sort_values('first_level_recruited')
        print(f'\n{p}: lost>50%: {[(r, l) for r, l in zip(lost.region, lost.first_level_lost_50pct)][:14]}')
        print(f'   gained>200%: {[(r, l) for r, l in zip(gain.region, gain.first_level_gained_200pct)][:14]}')
        print(f'   recruited: {[(r, l) for r, l in zip(recr.region, recr.first_level_recruited)][:14]}')
    print('\nBehaviour readouts:\n', beh.pivot_table(index=['readout', 'level'], columns='pattern', values='ratio').round(2).to_string())


if __name__ == '__main__':
    main(*sys.argv[1:])
