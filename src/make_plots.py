"""Step 4/6: charts from the result tables in results/data/ -> results/plots/*.png

Colours: one fixed colour per damage pattern everywhere (video, charts), grey for the
size-matched random controls. Dark surface to match the video.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SURF, INK, INK2, GRID, AXIS = '#191919', '#efefef', '#9c9c9c', '#303030', '#474747'
COL = {'dopamine': '#338ced', 'gaba': '#e76624', 'synapse': '#00a888', 'motor': '#d28e05'}
CTRL = '#9c9c9c'
NAME = {'dopamine': "Parkinson's-type", 'gaba': 'Epilepsy-type', 'synapse': "Alzheimer's-type", 'motor': 'MND-type'}
WHAT = {'dopamine': 'dopamine neurons silenced', 'gaba': 'inhibitory (GABA) neurons silenced',
        'synapse': 'synapses weakened, spreading from the mushroom body', 'motor': 'descending + motor neurons silenced'}
PATS = ['dopamine', 'gaba', 'synapse', 'motor']
STIM_LABEL = {'taste_sugar': 'sugar', 'taste_water': 'water', 'touch': 'touch', 'smell': 'smell', 'vision': 'vision',
              'ocelli': 'ocelli', 'all_senses': 'all senses'}
NOTE = 'Simulated damage patterns in a fruit fly brain model. Not a clinical tool.'

plt.rcParams.update({
    'font.family': 'Segoe UI', 'font.size': 12, 'figure.facecolor': SURF, 'axes.facecolor': SURF,
    'savefig.facecolor': SURF, 'text.color': INK, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.edgecolor': AXIS, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
    'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.axisbelow': True, 'axes.titlesize': 13,
    'axes.titleweight': 'semibold', 'axes.titlelocation': 'left', 'figure.dpi': 150,
})


def finish(fig, title, sub, path, head_in=1.35, foot_in=0.95, top=None):
    """Title block and footnote placed in inches, so they never collide with the plot."""
    h = fig.get_figheight()
    fig.text(0.035, 1 - 0.14 / h, title, fontsize=18, fontweight='semibold', va='top', color=INK)
    fig.text(0.035, 1 - 0.58 / h, sub, fontsize=11, va='top', color=INK2)
    fig.text(0.035, 0.07 / h, NOTE, fontsize=9, color='#6c6c6c', va='bottom')
    fig.subplots_adjust(top=1 - head_in / h, bottom=foot_in / h)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print('wrote', path.name)


def small_multiples(df, ycol, ylabel, title, sub, path, level='level', log=False, chance=None, pct=False,
                    lo=None, hi=None):
    fig, axes = plt.subplots(1, 4, figsize=(15, 5.6), sharey=True)
    for ax, p in zip(axes, PATS):
        t = df[df.pattern == p].sort_values(level)
        c = df[df.pattern == 'rand_' + p].sort_values(level)
        x0 = [0] + list(t[level] * 100)
        base = 1.0
        if len(c):
            ax.plot([0] + list(c[level] * 100), [base] + list(c[ycol]), color=CTRL, lw=1.6, zorder=2)
        ax.plot(x0, [base] + list(t[ycol]), color=COL[p], lw=2.4, zorder=3, marker='o', ms=4.5,
                markeredgecolor=SURF, markeredgewidth=1)
        end = t[ycol].iloc[-1]
        fmt = (lambda v: f'{v * 100:.0f}%') if pct else (lambda v: f'{v:.2f}x' if v < 10 else f'{v:.0f}x')
        dy_main, dy_c = 0, 0
        if len(c):
            ce = c[ycol].iloc[-1]
            close = (abs(np.log10(ce + 1e-9) - np.log10(end + 1e-9)) < 0.22) if log else (abs(ce - end) < 0.09)
            if close:                                   # push the two end labels apart
                dy_main, dy_c = (8, -8) if end >= ce else (-8, 8)
            ax.annotate(f'random {fmt(ce)}', (100, ce), xytext=(7, dy_c), textcoords='offset points', color=INK2,
                        fontsize=9.5, va='center')
        ax.annotate(fmt(end), (100, end), xytext=(7, dy_main), textcoords='offset points', color=INK, fontsize=11,
                    fontweight='semibold', va='center')
        if chance is not None:
            ax.axhline(chance, color=AXIS, lw=1)
            if ax is axes[0]:
                ax.text(2, chance + 0.012, 'chance', color=INK2, fontsize=9.5)
        ax.set_title(f'{NAME[p]} damage', pad=24)
        ax.text(0, 1.02, WHAT[p], transform=ax.transAxes, fontsize=9.5, color=INK2, va='bottom')
        ax.set_xlabel('damage level (%)')
        ax.set_xlim(0, 140)
        ax.set_xticks([0, 25, 50, 75, 100])
        if log:
            ax.set_yscale('log')
        if lo is not None:
            ax.set_ylim(lo, hi)
        if pct:
            ax.yaxis.set_major_formatter(lambda v, _: f'{v * 100:.0f}%')
        elif log:
            ax.yaxis.set_major_formatter(lambda v, _: f'{v:g}x')
    axes[0].set_ylabel(ylabel)
    handles = [plt.Line2D([], [], color=INK, lw=2.4, marker='o', ms=4.5), plt.Line2D([], [], color=CTRL, lw=1.6)]
    fig.legend(handles, ['the damage pattern', 'same amount of damage at random places'], loc='upper left',
               bbox_to_anchor=(0.028, 1 - 0.80 / fig.get_figheight()), frameon=False, fontsize=10.5, labelcolor=INK2, ncol=2)
    fig.subplots_adjust(left=0.065, right=0.985, wspace=0.09)
    finish(fig, title, sub, path, head_in=1.75)


def region_heatmaps(d, out):
    reg = pd.read_csv(d / 'activity_by_region.csv')
    fo = pd.read_csv(d / 'region_failure_order.csv')
    cmap = LinearSegmentedColormap.from_list('div', ['#84b9f3', '#257de0', '#123a6b', '#383838', '#7a2a2b', '#dc3c3d', '#f6a6a6'])
    for p in PATS:
        t = reg[(reg.pattern == p) & (reg.stimulus == 'all_senses')]
        f = fo[(fo.pattern == p) & (fo.stimulus == 'all_senses')].set_index('region')
        piv = t.pivot(index='region', columns='damage_level', values='spikes_per_s')
        base = t.drop_duplicates('region').set_index('region').healthy_spikes_per_s
        keep = [r for r in piv.index if base[r] >= 20 or piv.loc[r].max() >= 100]
        ratio = (piv.loc[keep] + 5).div(base[keep] + 5, axis=0)            # +5 spikes/s keeps silent regions finite
        # rows in the order the regions fail (first crossing of a failure line), then by size of change
        cols3 = ['first_level_lost_50pct', 'first_level_gained_200pct', 'first_level_recruited']
        first = f.reindex(ratio.index)[cols3].min(axis=1).fillna(9.0)
        size = np.log2(ratio).mean(1).abs()
        order = pd.DataFrame({'first': first, 'size': -size}).sort_values(['first', 'size']).index
        ratio = ratio.loc[order]
        fig, ax = plt.subplots(figsize=(10.6, 0.27 * len(order) + 2.3))
        im = ax.imshow(np.log2(ratio.values), cmap=cmap, vmin=-4, vmax=4, aspect='auto')
        ax.set_xticks(range(ratio.shape[1]), [f'{int(round(c * 100))}' for c in ratio.columns])
        names = t.drop_duplicates('region').set_index('region').region_name
        ax.set_yticks(range(len(order)), [f'{names[r]}  {r}' for r in order], fontsize=9.5)
        ax.set_xlabel('damage level (%)')
        ax.grid(False)
        ax.set_xticks(np.arange(-.5, ratio.shape[1]), minor=True)
        ax.set_yticks(np.arange(-.5, len(order)), minor=True)
        ax.grid(which='minor', color=SURF, linewidth=2)
        ax.tick_params(which='both', length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        # mark the first level at which a region crosses the failure line
        for yi, r in enumerate(order):
            for col, mk in (('first_level_lost_50pct', 'v'), ('first_level_gained_200pct', '^'), ('first_level_recruited', '^')):
                lv = f.loc[r, col] if r in f.index else np.nan
                if not np.isnan(lv):
                    ax.plot(int(round(lv * 10)) - 1, yi, marker=mk, color=INK, ms=5.5, markeredgecolor=SURF, markeredgewidth=0.8)
        cax = fig.add_axes([0.83, 0.30, 0.018, 0.40])
        cb = fig.colorbar(im, cax=cax, ticks=[-4, -2, -1, 0, 1, 2, 4])
        cb.ax.set_yticklabels(['1/16 or less', '1/4', 'half', 'same as healthy', '2x', '4x', '16x or more'], fontsize=9)
        cb.outline.set_visible(False)
        hgt = fig.get_figheight()
        fig.subplots_adjust(left=0.46, right=0.80, top=1 - 1.45 / hgt, bottom=0.75 / hgt)
        fig.text(0.035, 1 - 0.14 / hgt, f'{NAME[p]} damage: activity by brain region', fontsize=17, fontweight='semibold', va='top')
        fig.text(0.035, 1 - 0.56 / hgt, f'{WHAT[p]}. All senses stimulated. Rows are in the order the regions fail.',
                 fontsize=10.5, color=INK2, va='top')
        fig.text(0.035, 1 - 0.86 / hgt, '\u25bc first loses more than half      \u25b2 first rises past 3x healthy (or a silent region wakes up)',
                 fontsize=10, color=INK2, va='top')
        fig.text(0.035, 0.07 / hgt, NOTE, fontsize=9, color='#6c6c6c', va='bottom')
        fig.savefig(out / f'activity_by_region_{p}.png', dpi=150)
        plt.close(fig)
        print('wrote', f'activity_by_region_{p}.png')


def per_stimulus(d, out):
    net = pd.read_csv(d / 'network_activity.csv')
    fig, axes = plt.subplots(1, 4, figsize=(15, 5.6), sharey=True)
    stims = list(STIM_LABEL)
    for ax, p in zip(axes, PATS):
        t = net[net.pattern == p]
        ends = []
        for s in stims:
            u = t[t.stim == s].sort_values('level')
            ax.plot([0] + list(u.level * 100), [1] + list(u.activity_ratio.clip(lower=1e-3)), color=COL[p], lw=1.6, alpha=0.9)
            ends.append((float(u.activity_ratio.clip(lower=1e-3).iloc[-1]), STIM_LABEL[s]))
        ends.sort()
        if ends[-1][0] / ends[0][0] < 2.5:              # lines stay together: one honest range label
            ax.text(103, np.sqrt(ends[0][0] * ends[-1][0]), f'all 7 stimuli\n{ends[0][0]:.2f}x to {ends[-1][0]:.2f}x',
                    fontsize=9, color=INK2, va='center', linespacing=1.35)
        else:                                           # direct labels at line ends, nudged apart in log space
            ys = []
            for v, lab in ends:
                y = np.log10(v)
                if ys and y - ys[-1] < 0.17:
                    y = ys[-1] + 0.17
                ys.append(y)
                ax.text(103, 10 ** y, lab + (' (silent)' if v <= 1.001e-3 else ''), fontsize=9, color=INK2, va='center')
        ax.set_yscale('log')
        ax.set_title(f'{NAME[p]} damage')
        ax.set_xlabel('damage level (%)')
        ax.set_xlim(0, 142)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.yaxis.set_major_formatter(lambda v, _: f'{v:g}x')
    axes[0].set_ylabel('brain response vs healthy (log scale)')
    fig.subplots_adjust(left=0.065, right=0.985, wspace=0.09)
    finish(fig, 'The same damage does different things to different senses',
           'Whole-brain response to each stimulus, relative to the healthy brain (1x = unchanged). One line per stimulus.',
           out / 'response_by_stimulus.png')


def runaway(d, out):
    tc = pd.read_csv(d / 'timecourse.csv')
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    ramp = LinearSegmentedColormap.from_list('o', ['#5a2a12', '#e76624', '#ffd9c2'])
    for ax, s in zip(axes, ['taste_sugar', 'touch', 'all_senses']):
        h = tc[(tc.pattern == 'healthy') & (tc.stimulus == s)]
        ends = []
        for lv in [0.2, 0.4, 0.6, 0.8, 0.9, 1.0]:
            u = tc[(tc.pattern == 'gaba') & (tc.stimulus == s) & np.isclose(tc.damage_level, lv)]
            ax.plot(u.t_ms, u.spikes_per_10ms.clip(lower=1), color=ramp(lv), lw=1.8)
            ends.append((max(float(u.spikes_per_10ms.iloc[-5:].mean()), 1), f'{int(lv * 100)}%', INK2))
        ax.plot(h.t_ms, h.spikes_per_10ms.clip(lower=1), color=INK, lw=2)
        ends.append((max(float(h.spikes_per_10ms.iloc[-5:].mean()), 1), 'healthy', INK))
        ends.sort()
        lo_, hi_ = np.log10(max(1, tc[tc.stimulus == s].spikes_per_10ms.clip(lower=1).min())), np.log10(ends[-1][0])
        gap, prev = 0.055 * max(hi_ - lo_, 0.2), None
        for v, lab, colr in ends:                         # nudge labels apart in log space
            y = np.log10(v) if prev is None else max(np.log10(v), prev + gap)
            prev = y
            ax.text(1012, 10 ** y, lab, fontsize=9, color=colr, va='center')
        ax.set_yscale('log')
        ax.set_xlim(0, 1130)
        ax.set_title(f'Stimulus: {STIM_LABEL[s]}')
        ax.set_xlabel('time since the stimulus started (ms)')
    axes[0].set_ylabel('spikes in the whole brain per 10 ms (log)')
    fig.subplots_adjust(left=0.065, right=0.985, wspace=0.2)
    finish(fig, 'Epilepsy-type damage: when inhibition goes, activity runs away',
           'Whole-brain spikes over one second, as more inhibitory neurons are silenced (percent labels). White = healthy brain.',
           out / 'epilepsy_type_runaway.png')


def behaviour(d, out):
    b = pd.read_csv(d / 'behaviour_readouts.csv')
    reads = [('feeding_MN9 (sugar)', 'Feeding motor neuron MN9, sugar on the tongue'),
             ('grooming_aDN1_aDN2 (touch)', 'Antennal grooming command neurons, touch on the antenna')]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    for ax, (r, ttl) in zip(axes, reads):
        ys = []
        for p in PATS:
            u = b[(b.readout == r) & (b.pattern == p)].sort_values('level')
            y = [1] + list(u.ratio)
            ax.plot([0] + list(u.level * 100), y, color=COL[p], lw=2.2, marker='o', ms=4, markeredgecolor=SURF, markeredgewidth=1)
            ys.append((y[-1], p))
        ys.sort()
        span = max(v for v, _ in ys) - min(v for v, _ in ys) + 1e-9
        groups = []                                       # lines that end together share one label
        for v, p in ys:
            if groups and v - groups[-1][0] < 0.04 * span:
                groups[-1][1].append(NAME[p])
            else:
                groups.append([v, [NAME[p]]])
        prev = None
        for v, names in groups:
            yy = v if prev is None or v - prev > 0.07 * span else prev + 0.07 * span
            prev = yy
            ax.text(103, yy, ' and '.join(names), fontsize=10, color=INK, va='center')
        ax.set_xlim(0, 160)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_title(ttl)
        ax.set_xlabel('damage level (%)')
        ax.yaxis.set_major_formatter(lambda v, _: f'{v:g}x')
    axes[0].set_ylabel('firing rate vs healthy')
    hz = b[(b.pattern == 'healthy')].set_index('readout').rate_hz
    fig.subplots_adjust(left=0.07, right=0.985, wspace=0.16)
    finish(fig, 'Two behaviours the published model gets right, under damage',
           f'Healthy rates: MN9 {hz[reads[0][0]]:.0f} Hz, grooming neurons {hz[reads[1][0]]:.0f} Hz. '
           'In the MND-type pattern a silenced neuron counts as 0 Hz.', out / 'behaviour_readouts.png')


def validation(out):
    import torch
    sys.path.insert(0, str(ROOT / 'src'))
    import stimuli as S
    from engine import FlyBrain
    fb = FlyBrain('783')
    ref = np.load(ROOT / 'work/brian_ref/sugar_100Hz_v783.npz')['counts'].mean(0)
    mine = fb.run(fb.stim_vector(S.SUGAR_R, 100.0), B=30, seed=5)['counts'].mean(0)
    rates = [10, 20, 40, 60, 80, 100, 120, 140, 160, 180, 200]
    stim = np.stack([fb.stim_vector(S.SUGAR_R, r) for r in rates for _ in range(6)])
    c = fb.run(stim, seed=8)['counts'][:, fb.id2i[S.MN9_LEFT]].reshape(len(rates), 6)
    pd.DataFrame({'sugar_rate_hz': rates, 'MN9_hz_mean': c.mean(1), 'MN9_hz_sd': c.std(1)}).to_csv(
        ROOT / 'results/data/validation_sugar_dose_response.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.9))
    ax = axes[0]
    m = (ref > 0) | (mine > 0)
    ax.plot([0.03, 300], [0.03, 300], color=AXIS, lw=1)
    ax.scatter(ref[m] + 0.03, mine[m] + 0.03, s=14, color='#338ced', alpha=0.75, edgecolors=SURF, linewidths=0.4)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('original Brian2 model, firing rate (Hz)')
    ax.set_ylabel('GPU version used here, firing rate (Hz)')
    r = np.corrcoef(ref[m], mine[m])[0, 1]
    ax.set_title(f'Same neurons, same rates (r = {r:.3f}, {int(m.sum())} active neurons)')
    ax = axes[1]
    ax.errorbar(rates, c.mean(1), yerr=c.std(1), color='#338ced', lw=2.2, marker='o', ms=5, markeredgecolor=SURF, capsize=0)
    ax.set_xlabel('sugar-sensing neuron firing rate (Hz)')
    ax.set_ylabel('feeding motor neuron MN9 (Hz)')
    ax.set_title('More sugar, more feeding drive (as in Shiu et al. Fig. 1)')
    fig.subplots_adjust(left=0.08, right=0.98, wspace=0.22)
    finish(fig, 'Model check: the GPU version reproduces the published Brian2 model',
           'Sugar stimulus, healthy brain. Left: every active neuron, Brian2 vs GPU. Right: dose response of the feeding neuron.',
           out / 'engine_validation.png')


def readers(d, out):
    v = pd.read_csv(d / 'decoding_accuracy_variants.csv')
    rows = [('fixed reader', 'Reader tuned to the healthy brain'),
            ('pattern only', 'Reader that ignores strength and looks only at the pattern')]
    fig, axes = plt.subplots(2, 4, figsize=(15, 8.6), sharey=True, sharex=True)
    for ri, (reader, rlab) in enumerate(rows):
        for ax, p in zip(axes[ri], PATS):
            ends = []
            for where, colr, lw, mk in (('inside the brain', INK, 1.8, None), ('output neurons', COL[p], 2.4, 'o')):
                u = v[(v.reader == reader) & (v.read_from == where) & (v.pattern == p)].sort_values('damage_level')
                ax.plot([0] + list(u.damage_level * 100), [1] + list(u.accuracy), color=colr, lw=lw, marker=mk, ms=4.5,
                        markeredgecolor=SURF, markeredgewidth=1, zorder=3 if mk else 2)
                ends.append((float(u.accuracy.iloc[-1]), 'outputs' if mk else 'inside'))
            ends.sort()
            gap = ends[1][0] - ends[0][0]
            for k, (val, lab) in enumerate(ends):
                dy = 0 if gap > 0.09 else (-8 if k == 0 else 8)
                ax.annotate(f'{lab} {val * 100:.0f}%', (100, val), xytext=(7, dy), textcoords='offset points', color=INK,
                            fontsize=10, va='center')
            ax.axhline(1 / 7, color=AXIS, lw=1)
            if ri == 0 and ax is axes[0][0]:
                ax.text(2, 1 / 7 + 0.015, 'chance', color=INK2, fontsize=9.5)
            ax.set_xlim(0, 145)
            ax.set_ylim(0, 1.06)
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.yaxis.set_major_formatter(lambda val, _: f'{val * 100:.0f}%')
            if ri == 0:
                ax.set_title(f'{NAME[p]} damage')
            else:
                ax.set_xlabel('damage level (%)')
        axes[ri][0].set_ylabel('read-out accuracy')
        axes[ri][0].text(0, 1.115 if ri == 0 else 1.03, rlab, transform=axes[ri][0].transAxes, fontsize=10.5, color=INK2, va='bottom')
    for ax in axes[0]:
        ax.title.set_position((0, 1.0))
        ax.set_title(ax.get_title(), pad=30)
    handles = [plt.Line2D([], [], color=INK2, lw=2.4, marker='o', ms=4.5), plt.Line2D([], [], color=INK, lw=1.8)]
    fig.legend(handles, ['read from the neurons that leave the brain (coloured line)', 'read from neurons inside the brain (white line)'],
               loc='upper left', bbox_to_anchor=(0.028, 1 - 0.80 / fig.get_figheight()), frameon=False, fontsize=10.5,
               labelcolor=INK2, ncol=2)
    fig.subplots_adjust(left=0.065, right=0.985, wspace=0.09, hspace=0.22)
    finish(fig, 'Is the signal lost, or just unable to get out?',
           'Same test, four ways: reading the brain\u2019s outputs or its interior, with a strict reader or one that only looks at the pattern.',
           out / 'readout_inside_vs_output.png', head_in=1.95)


def main(data='data'):
    d = ROOT / 'results' / data
    out = ROOT / 'results' / ('plots' if data == 'data' else 'plots_partial')
    out.mkdir(parents=True, exist_ok=True)
    acc = pd.read_csv(d / 'decoding_accuracy.csv')
    acc = acc[acc.stimulus == 'ALL'].rename(columns={'damage_level': 'level'})
    hacc = float(acc[acc.pattern == 'healthy'].accuracy.iloc[0])
    small_multiples(acc, 'accuracy', 'read-out accuracy', 'Can the brain\u2019s output still tell the senses apart?',
                    f'A simple decoder reads the neurons that leave the brain and guesses which of 7 stimuli was given. '
                    f'Healthy brain: {hacc * 100:.0f}% correct.', out / 'readout_accuracy.png', chance=1 / 7, pct=True, lo=0, hi=1.06)
    pooled = pd.read_csv(d / 'network_activity_pooled.csv')
    small_multiples(pooled, 'activity_ratio', 'brain response vs healthy (log scale)',
                    'How much does the whole brain\u2019s response change?',
                    'Spikes per second outside the stimulated sensory neurons, relative to healthy. Typical value over the 7 stimuli (geometric mean).',
                    out / 'network_activity.png', log=True)
    per_stimulus(d, out)
    readers(d, out)
    region_heatmaps(d, out)
    runaway(d, out)
    behaviour(d, out)
    if data == 'data' and '--no-validation' not in sys.argv:
        validation(out)


if __name__ == '__main__':
    main(*[a for a in sys.argv[1:] if not a.startswith('--')])
