"""Build what the website needs: site/data.js (every number the page shows) and site/media/.

Numbers come from results/data/*.csv and the body simulation files in work/body/.
Pictures and clips are cut from the finished film and the fly clips, so the page shows
exactly what was simulated. No torch needed.

Usage:  python make_site.py            data and media
        python make_site.py data       numbers only
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / 'site'
FPS = 30
sys.path.insert(0, str(ROOT / 'src'))
from narration_script import schedule  # noqa: E402

SCENES, _ = schedule()                 # the same scene lengths as the film
HERO = (260, 30, 1400, 790)            # the brain without the words under it
PAIR_R = (980, 190, 900, 500)


def start(name):
    s = 0
    for n, k in SCENES:
        if n == name:
            return s
        s += k
    raise KeyError(name)


def data():
    d = ROOT / 'results' / 'data'
    v = pd.read_csv(d / 'decoding_accuracy_variants.csv')
    n = pd.read_csv(d / 'network_activity.csv')
    n = n[n.stim == 'all_senses']
    levels = [round(0.1 * i, 1) for i in range(11)]

    def acc(pat, rf, reader='fixed reader'):
        out = [1.0]
        for lv in levels[1:]:
            q = v[(v.pattern == pat) & (v.read_from == rf) & (v.reader == reader) & np.isclose(v.damage_level, lv)]
            out.append(round(float(q.accuracy.iloc[0]), 4))
        return out

    def act(pat):
        return [1.0] + [round(float(n[(n.pattern == pat) & np.isclose(n.level, lv)].activity_ratio.iloc[0]), 4) for lv in levels[1:]]

    bd = pd.read_csv(d / 'body_drive_by_level.csv')
    bw = pd.read_csv(d / 'body_walk_summary.csv')
    walk = {}
    for name in ('walk_healthy', 'walk_damaged'):
        z = np.load(ROOT / 'work' / 'body' / f'{name}.npz')
        sm = lambda x: np.convolve(np.pad(x, 4, mode='edge'), np.ones(9) / 9, mode='valid')
        xy = np.stack([sm(z['xy'][:, 0]), sm(z['xy'][:, 1])], 1)
        walk[name] = {'left': np.round(z['drive'][::2, 0], 3).tolist(), 'right': np.round(z['drive'][::2, 1], 3).tolist(),
                      'dist': np.round(z['dist_mm'][::2], 2).tolist(), 'x': np.round(xy[::2, 0], 2).tolist(),
                      'y': np.round(xy[::2, 1], 2).tolist()}
        n_frames = len(z['t'])
    sugar = {}
    for name in ('sugar_healthy', 'sugar_40', 'sugar_80'):
        z = np.load(ROOT / 'work' / 'body' / f'{name}.npz')
        sugar[name] = float(np.round(z['proboscis'][40:].mean(), 3))
    dz = np.load(ROOT / 'work' / 'body' / 'drive.npz')
    healthy_mn9 = float(dz['healthy_mn9']) / len(dz['mn9']) / (float(dz['frame_ms']) / 1000.0)
    out = {
        'levels': [int(round(lv * 100)) for lv in levels],
        'activity': act('motor'), 'readInside': acc('motor', 'inside the brain'), 'readOutput': acc('motor', 'output neurons'),
        'readOutputPattern': acc('motor', 'output neurons', 'pattern only'),
        'randOutput': acc('rand_motor', 'output neurons'), 'randActivity': act('rand_motor'),
        'chance': round(1 / 7, 4),
        'silenced': bd.output_neurons_silenced.astype(int).tolist(),
        'outLeft': bd.left_output_vs_healthy.round(3).tolist(), 'outRight': bd.right_output_vs_healthy.round(3).tolist(),
        'insideActivity': bd.inside_activity_vs_healthy.round(3).tolist(),
        'mn9Hz': bd.mn9_rate_hz.round(1).tolist(), 'mn9HealthyHz': round(healthy_mn9, 1),
        'speedDamaged': bw.damaged_fly_speed_mm_per_s.round(2).tolist(), 'speedHealthy': bw.healthy_fly_speed_mm_per_s.round(2).tolist(),
        'legLeft': bw.left_leg_strength.round(3).tolist(), 'legRight': bw.right_leg_strength.round(3).tolist(),
        'walk': walk, 'walkFrames': n_frames, 'walkFps': FPS, 'framesPerLevel': 60, 'levelsInClip': 11,
        'sugarExtension': sugar,
    }
    SITE.mkdir(exist_ok=True)
    (SITE / 'data.js').write_text('// Written by src/make_site.py from results/data and work/body. Do not edit by hand.\n'
                                  'window.FLY = ' + json.dumps(out, separators=(',', ':')) + ';\n', encoding='utf-8')
    print('wrote site/data.js', round((SITE / 'data.js').stat().st_size / 1024), 'KB')


def media():
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    M = SITE / 'media'
    M.mkdir(parents=True, exist_ok=True)
    V = ROOT / 'results' / 'video'
    B = ROOT / 'work' / 'body'
    film = V / 'mnd_film_16x9_silent.mp4'
    run = lambda *a: subprocess.run([ff, '-y', '-loglevel', 'error', *map(str, a)], check=True)
    crop = lambda b: f'crop={b[2]}:{b[3]}:{b[0]}:{b[1]}'
    h264 = lambda crf: ['-c:v', 'libx264', '-preset', 'slow', '-crf', str(crf), '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-an']
    t = lambda scene, f=0: f'{(start(scene) + f) / FPS:.3f}'

    # stills: the whole brain face on, and the close view of the output neurons
    run('-ss', t('map', 30), '-i', film, '-frames:v', '1', '-vf', crop(HERO) + ',scale=1400:-2', '-q:v', '3', M / 'map.jpg')
    n_way = dict(SCENES)['wayout']
    run('-ss', t('wayout', n_way - 45), '-i', film, '-frames:v', '1', '-vf', 'crop=1920:850:0:0,scale=1400:-2', '-q:v', '3', M / 'wayout.jpg')
    for old in ('hero.mp4', 'hero.jpg', 'control.jpg'):              # from the first version of the page
        (M / old).unlink(missing_ok=True)
    # the damaged brain at every level (2 s each)
    for li in range(11):
        run('-ss', t('damage', li * 60 + 6), '-t', '1.8', '-i', film, '-vf', crop(PAIR_R) + ',scale=720:400', *h264(27), M / f'damage_{li * 10:03d}.mp4')
        run('-ss', t('damage', li * 60 + 45), '-i', film, '-frames:v', '1', '-vf', crop(PAIR_R) + ',scale=720:400', '-q:v', '4', M / f'damage_{li * 10:03d}.jpg')
    # the two flies side by side, perfectly in step
    run('-i', B / 'walk_healthy.mp4', '-i', B / 'walk_damaged.mp4', '-filter_complex',
        '[0:v]scale=800:450[a];[1:v]scale=800:450[b];[a][b]hstack=inputs=2', *h264(25), M / 'walk.mp4')
    run('-ss', '10', '-i', M / 'walk.mp4', '-frames:v', '1', '-q:v', '4', M / 'walk.jpg')
    for name in ('sugar_healthy', 'sugar_40', 'sugar_80'):
        run('-i', B / f'{name}.mp4', '-vf', 'scale=640:360', *h264(25), M / f'{name}.mp4')
        run('-ss', '3.8', '-i', B / f'{name}.mp4', '-frames:v', '1', '-vf', 'scale=640:360', '-q:v', '4', M / f'{name}.jpg')
    # the whole film, web size, with its sound, and its cover
    full = V / 'mnd_film_16x9.mp4'
    if full.exists():
        run('-i', full, '-vf', 'scale=1280:720', '-c:v', 'libx264', '-preset', 'slow', '-crf', '23', '-pix_fmt', 'yuv420p',
            '-c:a', 'aac', '-b:a', '128k', '-movflags', '+faststart', M / 'film.mp4')
    thumb = V / 'mnd_thumbnail_16x9.png'
    if thumb.exists():
        run('-i', thumb, '-vf', 'scale=1280:720', '-q:v', '3', M / 'film.jpg')
        run('-i', thumb, '-vf', 'scale=1200:-2', '-q:v', '3', SITE / 'og.jpg')
    shot = ROOT / 'work' / 'github' / 'repo.png'
    if shot.exists():
        run('-i', shot, '-vf', 'scale=1400:-2', '-q:v', '3', M / 'github.jpg')
    tot = sum(f.stat().st_size for f in M.iterdir())
    print('wrote site/media:', len(list(M.iterdir())), 'files,', round(tot / 1e6, 1), 'MB')


if __name__ == '__main__':
    which = sys.argv[1:] or ['data', 'media']
    if 'data' in which:
        data()
    if 'media' in which:
        media()
