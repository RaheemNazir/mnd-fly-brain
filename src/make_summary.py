"""Step 6: write results/summary.md. Tables are filled from the CSV files; the prose is hand-written
around numbers that were checked against those same files."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / 'results' / 'data'
PATS = ['dopamine', 'gaba', 'synapse', 'motor']
NAME = {'dopamine': "Parkinson's-type", 'gaba': 'Epilepsy-type', 'synapse': "Alzheimer's-type", 'motor': 'MND-type'}
DISCLAIMER = ('This is a computational model using insect neural wiring. It demonstrates how different damage '
              'patterns affect network function. It is not a clinical tool and does not make claims about human '
              'disease progression.')

ROB_NOTE = ("The four headline results held at all three settings. Parkinson's-type: read-out 100% throughout, activity down to 79% at full damage. Epilepsy-type: activity about 2.7 times healthy at full damage with all senses, and read-out falling to 43% to 57%. Alzheimer's-type: activity down to 6% to 7%, read-out at chance at full damage, the fan-shaped body failing first at 20% damage, and a pattern-only reader still 100% correct at 50% damage. MND-type: activity 99%, output read-out at chance, and read-out from inside the brain 100% at every level tested. What did move was fine detail: exact accuracy values in the middle range shifted by up to about 10 percentage points (each is based on only 21 trials here), and the level at which individual regions crossed a failure line shifted by one step in several cases. For example, the fan-shaped body under Parkinson's-type damage lost half its activity at 50% damage with weaker connections, 60% at the published setting and 80% with stronger connections. Treat the exact order of regions as approximate and the four overall behaviours as the solid part.")


def md_table(df):
    head = '| ' + ' | '.join(df.columns) + ' |\n|' + '---|' * len(df.columns) + '\n'
    return head + '\n'.join('| ' + ' | '.join(str(v) for v in r) + ' |' for r in df.values) + '\n'


def pct(x):
    return f'{x * 100:.0f}%'


def ratio(x):
    return f'{x:.2f}x' if x < 10 else f'{x:.0f}x'


def level_table(df, col, fmt, level_col):
    rows = []
    for lv in sorted(df[level_col].unique()):
        if lv == 0:
            continue
        r = [f'{int(round(lv * 100))}%']
        for p in PATS:
            for q in (p, 'rand_' + p):
                v = df[(df.pattern == q) & (df[level_col] == lv)][col]
                r.append(fmt(float(v.iloc[0])) if len(v) else '')
        rows.append(r)
    cols = ['Damage level']
    for p in PATS:
        cols += [NAME[p], 'random']
    return md_table(pd.DataFrame(rows, columns=cols))


def order_table():
    fo = pd.read_csv(D / 'region_failure_order.csv')
    fo = fo[fo.stimulus == 'all_senses']
    rows = []
    for p in PATS:
        t = fo[fo.pattern == p]
        for col, what in (('first_level_lost_50pct', 'lost more than half'),
                          ('first_level_gained_200pct', 'rose past 3x healthy'),
                          ('first_level_recruited', 'silent region woke up')):
            u = t.dropna(subset=[col])
            for lv, g in u.groupby(col):
                names = ', '.join(n.split(' (')[0] for n in g.sort_values('region_name').region_name)
                rows.append([NAME[p], f'{int(round(lv * 100))}%', what, names])
    df = pd.DataFrame(rows, columns=['Damage pattern', 'Damage level', 'What happened', 'Regions crossing the line at this level'])
    df['k'] = df['Damage level'].str.rstrip('%').astype(int)
    df['pk'] = df['Damage pattern'].map({NAME[p]: i for i, p in enumerate(PATS)})
    return md_table(df.sort_values(['pk', 'k']).drop(columns=['k', 'pk']))


def validation_table():
    v = pd.read_csv(D / 'engine_validation.csv').set_index('test')
    rows = [['Small test network, 300 neurons, 500 ms', f"{v.loc['A_exact_300_neurons', 'brian_spikes']:.0f} spikes",
             f"{v.loc['A_exact_300_neurons', 'engine_spikes']:.0f} spikes", 'every spike identical']]
    lab = {'B_sugar_100Hz_v783': 'Whole brain, sugar at 100 Hz', 'B_sugar_100Hz_CB0246': 'Same, one feeding neuron (CB0246) silenced',
           'B_vinegar_100Hz_300ms': 'Whole brain, smell at 100 Hz (300 ms)',
           'B_sugar_100Hz_gaba100_300ms': 'Sugar with all inhibitory neurons silenced (300 ms)'}
    for k, name in lab.items():
        r = v.loc[k]
        rows.append([name, f'{r.brian_spikes_per_s:,.0f} spikes/s ({r.brian_trials:.0f} trials)',
                     f'{r.engine_spikes_per_s:,.0f} spikes/s (16 trials, sd {r.engine_spikes_sd:,.0f})',
                     f'rate match r = {r.rate_correlation:.3f}'])
    return md_table(pd.DataFrame(rows, columns=['Test', 'Original Brian2 model', 'GPU version used here', 'Agreement']))


def robustness_table():
    rows = []
    for w, folder in (('0.25 (weaker)', 'robustness_w0.25'), ('0.275 (published)', None), ('0.30 (stronger)', 'robustness_w0.30')):
        d = D / folder if folder else D
        if not (d / 'network_activity.csv').exists():
            continue
        net = pd.read_csv(d / 'network_activity.csv')
        acc = pd.read_csv(d / 'decoding_accuracy.csv')
        var = pd.read_csv(d / 'decoding_accuracy_variants.csv')
        for lv in (0.5, 1.0):
            r = [w, f'{int(lv * 100)}%']
            for p in PATS:
                a = net[(net.pattern == p) & (net.level == lv) & (net.stim == 'all_senses')].activity_ratio.iloc[0]
                c = acc[(acc.pattern == p) & (acc.damage_level == lv) & (acc.stimulus == 'ALL')].accuracy.iloc[0]
                r.append(f'{ratio(a)}, {pct(c)}')
            i = var[(var.pattern == 'motor') & (var.damage_level == lv) & (var.read_from == 'inside the brain') &
                    (var.reader == 'fixed reader')].accuracy.iloc[0]
            r.append(pct(i))
            rows.append(r)
    if not rows:
        return None
    return md_table(pd.DataFrame(rows, columns=['Connection strength', 'Damage level'] + [NAME[p] for p in PATS] +
                                 ['MND-type, read from inside']))


def main():
    acc = pd.read_csv(D / 'decoding_accuracy.csv')
    acc = acc[acc.stimulus == 'ALL']
    net = pd.read_csv(D / 'network_activity.csv')
    alls = net[net.stim == 'all_senses']
    pooled = pd.read_csv(D / 'network_activity_pooled.csv')
    var = pd.read_csv(D / 'decoding_accuracy_variants.csv')
    v2 = var[var.pattern.isin(PATS)].copy()
    v2['col'] = v2.read_from + ', ' + v2.reader
    rows = []
    for p in PATS:
        for lv in (0.3, 0.5, 0.7, 0.9, 1.0):
            t = v2[(v2.pattern == p) & (v2.damage_level == lv)].set_index('col').accuracy
            rows.append([NAME[p], f'{int(lv * 100)}%', pct(t['output neurons, fixed reader']), pct(t['output neurons, pattern only']),
                         pct(t['inside the brain, fixed reader']), pct(t['inside the brain, pattern only'])])
    readers = md_table(pd.DataFrame(rows, columns=['Damage pattern', 'Damage level', 'Outputs, strict reader (headline)',
                                                   'Outputs, pattern only', 'Inside, strict reader', 'Inside, pattern only']))
    rob = robustness_table()
    rob_text = (f"""The whole comparison was repeated with every connection made about 9% weaker and about 9% stronger
(the model's single free strength setting, 0.25 and 0.30 instead of the published 0.275), at four damage levels with
3 runs each. Each cell shows activity with all senses stimulated, then read-out accuracy from the output neurons.

{rob}
""" if rob else '')
    template = (ROOT / 'src' / 'summary_template.md').read_text(encoding='utf-8')
    out = template.format(
        DISCLAIMER=DISCLAIMER,
        VALIDATION=validation_table(),
        ACC=level_table(acc, 'accuracy', pct, 'damage_level'),
        ACT_ALL=level_table(alls, 'activity_ratio', ratio, 'level'),
        ACT_GEO=level_table(pooled, 'activity_ratio', ratio, 'level'),
        READERS=readers,
        ORDER=order_table(),
        ROBUSTNESS=rob_text,
        ROBUSTNESS_NOTE=ROB_NOTE,
    )
    assert '\u2014' not in out and '\u2013' not in out, 'dash found'
    (ROOT / 'results' / 'summary.md').write_text(out, encoding='utf-8')
    print('wrote results/summary.md', len(out), 'chars')


if __name__ == '__main__':
    main()
