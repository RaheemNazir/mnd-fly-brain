"""Give each simulated brain a body: render the fly clips used in the film and on the website.

Reads the brain output saved by make_body_drive.py, turns it into leg strength and mouthpart
extension with the rule in drive_rule.py, and runs the NeuroMechFly body in physics
(fly_body.py). This file must not import torch (see fly_body.py).

Walk test (stimulus: all senses at once)
  walk_healthy  healthy brain for the whole clip
  walk_damaged  MND-type damage raised by 10% every 0.6 simulated seconds, 0% to 100%, then held
Sugar test (stimulus: sugar on the tongue; legs held still)
  sugar_healthy, sugar_40, sugar_80   0.3 s with no sugar, then sugar on

Two film frames = one 20 ms brain frame, so the clips play at 0.3 of real speed.
Output: work/body/<name>.mp4 and <name>.npz, results/data/body_walk_summary.csv
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import fly_body  # noqa: E402
from drive_rule import FRAME_MS, strength  # noqa: E402

FPS = 30
SLOW = 2 * 1000.0 / (FPS * FRAME_MS)    # 3.33: two film frames per 20 ms brain frame, so the steps are easy to follow
SKIP, SEG, HOLD = 5, 30, 45              # brain frames skipped at the start of each run / used per level / held at the end
SUGAR_REST, SUGAR_ON = 15, 45
SUGAR_XY = (1.02, 0.02)                  # mm, under the mouth of the standing fly (thorax rests at about x = 0.61)


def per_ctrl(x):
    """20 ms frames -> the body's control rate."""
    return np.repeat(x, int(round(fly_body.CTRL_HZ * FRAME_MS / 1000.0)), axis=0)


def path_mm(xy, frames_per_stride=9):
    """Distance covered so far. The body sways sideways with every stride (12 per second), so the
    position is first averaged over one stride; otherwise the sway would be counted as distance."""
    k = np.ones(frames_per_stride) / frames_per_stride
    pad = frames_per_stride // 2
    sm = np.stack([np.convolve(np.pad(xy[:, j], pad, mode='edge'), k, mode='valid') for j in range(2)], 1)
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(sm, axis=0), axis=1))])


def run(name, drive_frames, prob_frames, **kw):
    out = ROOT / 'work' / 'body' / f'{name}.mp4'
    rec = fly_body.run_body(per_ctrl(drive_frames), per_ctrl(prob_frames), out, fps=FPS, slowdown=SLOW, seed=None, **kw)
    rec = dict(rec)
    rec['dist_mm'] = path_mm(rec['xy'])
    np.savez(out.with_suffix('.npz'), **rec)
    print(name, 'frames', len(rec['t']), 'walked', round(float(rec['dist_mm'][-1]), 1), 'mm', flush=True)
    return rec


def main(which):
    d = np.load(ROOT / 'work' / 'body' / 'drive.npz')
    nL = len(d['levels'])
    wl, wr, m9 = d['walk_l'], d['walk_r'], d['mn9_counts']
    hl, hr, hm = float(d['healthy_l']), float(d['healthy_r']), float(d['healthy_mn9'])

    def walk_seq(rows, hold_row):
        seq = [np.stack([wl[r, SKIP:SKIP + SEG], wr[r, SKIP:SKIP + SEG]], 1) for r in rows]
        hold = np.stack([wl[hold_row, SKIP:SKIP + SEG], wr[hold_row, SKIP:SKIP + SEG]], 1)
        seq.append(np.tile(hold, (2, 1))[:HOLD])
        c = np.concatenate(seq)
        return np.stack([strength(c[:, 0], hl), strength(c[:, 1], hr)], 1)

    if 'walk' in which:
        dmg = walk_seq(range(nL), nL - 1)
        hea = walk_seq(range(nL, 2 * nL), nL)
        zero = np.zeros(len(dmg))
        run('walk_healthy', hea, zero)
        run('walk_damaged', dmg, zero)
    if 'walk' in which or 'summary' in which:
        dmg = walk_seq(range(nL), nL - 1)
        for n in ('walk_healthy', 'walk_damaged'):               # refresh the distance column in place
            f = ROOT / 'work' / 'body' / f'{n}.npz'
            z = dict(np.load(f))
            z['dist_mm'] = path_mm(z['xy'])
            np.savez(f, **z)
        rh, rd = (np.load(ROOT / 'work' / 'body' / f'{n}.npz') for n in ('walk_healthy', 'walk_damaged'))
        per = int(round(len(rd['t']) / len(dmg)))               # film frames per 20 ms brain frame
        head = np.unwrap(rd['heading'])
        rows = []
        for li in range(nL):
            a, b = li * SEG, (li + 1) * SEG - 1                   # brain frames of this damage level
            va, vb = a * per, b * per + per - 1                   # the same stretch in film frames
            sec = (b - a + 1) * FRAME_MS / 1000.0
            sm = lambda i: float(head[max(i - 8, 0):i + 9].mean())   # heading wobbles with every stride
            rows.append({'damage_level': round(float(d['levels'][li]), 1),
                         'left_leg_strength': round(float(dmg[a:b + 1, 0].mean()), 3),
                         'right_leg_strength': round(float(dmg[a:b + 1, 1].mean()), 3),
                         'damaged_fly_speed_mm_per_s': round(float((rd['dist_mm'][vb] - rd['dist_mm'][va]) / sec), 2),
                         'healthy_fly_speed_mm_per_s': round(float((rh['dist_mm'][vb] - rh['dist_mm'][va]) / sec), 2),
                         'damaged_fly_turn_deg': round(float(np.degrees(sm(vb) - sm(va))), 1)})
            print(rows[-1], flush=True)
        print('total walked, mm: healthy', round(float(rh['dist_mm'][-1]), 1), 'damaged', round(float(rd['dist_mm'][-1]), 1))
        with open(ROOT / 'results' / 'data' / 'body_walk_summary.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if 'sugar' in which:
        for name, row in (('sugar_healthy', nL), ('sugar_40', 4), ('sugar_80', 8)):
            on = strength(m9[row, SKIP:SKIP + SUGAR_ON], hm)
            p = np.concatenate([np.zeros(SUGAR_REST), on[:SUGAR_ON]])
            run(name, np.zeros((len(p), 2)), p, sugar_xy=SUGAR_XY)


if __name__ == '__main__':
    main(sys.argv[1:] or ['walk', 'sugar'])
