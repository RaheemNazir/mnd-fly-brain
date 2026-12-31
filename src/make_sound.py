"""Background sound for the film, made from the simulated brain activity itself.

There are no instruments, no notes and no melody. Three layers of shaped noise:
  bed     a soft, low room tone that is always there
  rain    a fine crackle whose loudness follows the number of spikes in the whole brain
  ticks   single clicks whose rate follows the spikes of the OUTPUT neurons in the damaged brain,
          so they thin out and stop as the output is silenced while the rain carries on

Input:  work/film_env.npz (written by `make_mnd_film.py --env`)
Output: results/video/mnd_film_sound.wav, then the sound is added to the silent films:
        results/video/mnd_film_16x9.mp4 and mnd_film_4x5.mp4
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
SR = 44100


def band(x, lo, hi, order=2):
    if lo is None:
        sos = signal.butter(order, hi, 'low', fs=SR, output='sos')
    elif hi is None:
        sos = signal.butter(order, lo, 'high', fs=SR, output='sos')
    else:
        sos = signal.butter(order, [lo, hi], 'band', fs=SR, output='sos')
    return signal.sosfilt(sos, x)


def main():
    z = np.load(ROOT / 'work' / 'film_env.npz')
    env, fps = z['env'], int(z['fps'])
    nF = len(env)
    n = int(nF / fps * SR)
    t = np.arange(n) / SR
    fi = np.minimum((t * fps).astype(int), nF - 1)
    rng = np.random.default_rng(7)
    smooth = lambda x, ms: signal.sosfiltfilt(signal.butter(1, 1000.0 / ms / 6, 'low', fs=SR, output='sos'), x)
    inside = smooth(env[fi, 0] / 8500.0, 180)                        # about 1 while the brain is active
    outp = np.clip(smooth(env[fi, 1] / 40.0, 120), 0, None)          # about 1 with all output neurons working

    L, R = np.zeros(n), np.zeros(n)
    # bed: low room tone, a little wider in stereo, breathing slowly
    for ch, seed in ((L, 1), (R, 2)):
        b = band(np.cumsum(np.random.default_rng(seed).standard_normal(n)) * 0.01, 40, 260)
        b /= np.abs(b).max()
        ch += 0.075 * b * (0.8 + 0.2 * np.sin(2 * np.pi * t / 11.0 + seed))
    # rain: many tiny grains, one per group of spikes
    for ch, seed in ((L, 3), (R, 4)):
        g = (np.random.default_rng(seed).random(n) < 0.035 * np.clip(inside, 0, 1.3)).astype(float)
        g *= np.random.default_rng(seed + 10).uniform(0.3, 1.0, n)
        k = np.exp(-np.arange(int(0.0015 * SR)) / (0.0004 * SR))
        ch += 0.095 * band(signal.fftconvolve(g, k, mode='same'), 1800, 7000)
    # ticks: single clicks from the output neurons, placed left or right at random
    hits = np.flatnonzero(rng.random(n) < (60.0 / SR) * np.clip(outp, 0, 1.5))
    k_len = int(0.02 * SR)
    for h in hits:
        m = min(k_len, n - h)
        grain = rng.standard_normal(m) * np.exp(-np.arange(m) / (0.0035 * SR))
        grain = band(grain, 900, 2600)
        pan, amp = rng.uniform(0.15, 0.85), rng.uniform(0.10, 0.22)
        L[h:h + m] += amp * (1 - pan) * grain
        R[h:h + m] += amp * pan * grain

    fade = np.clip(t / 1.5, 0, 1) * np.clip((t[-1] - t) / 3.0, 0, 1)
    st = np.stack([L, R], 1) * fade[:, None]
    st *= 10 ** (-24 / 20) / np.sqrt((st ** 2).mean())               # average level -24 dBFS: clear, but still background
    st = np.tanh(st / 0.7) * 0.7                                     # soft ceiling at -3 dBFS for the loudest clicks
    rms = 20 * np.log10(np.sqrt((st ** 2).mean()))
    out = ROOT / 'results' / 'video'
    wav = out / 'mnd_film_sound.wav'
    wavfile.write(wav, SR, (st * 32767).astype(np.int16))
    print(f'wrote {wav}  {n / SR:.1f} s  peak {20 * np.log10(np.abs(st).max()):.1f} dBFS  average level {rms:.1f} dBFS  ticks {len(hits)}')
    # loudness per scene, so the levels can be checked without listening
    a = 0
    for nme, k in zip(z['scenes'], z['lengths']):
        seg = st[int(a / fps * SR):int((a + k) / fps * SR)]
        print(f'  {nme:8s} {20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-9):6.1f} dBFS')
        a += k

    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    for name in ('mnd_film_16x9', 'mnd_film_4x5'):
        silent = out / f'{name}_silent.mp4'
        if not silent.exists():
            print('no silent film yet:', silent.name)
            continue
        cmd = [ff, '-y', '-loglevel', 'error', '-i', str(silent), '-i', str(wav), '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
               '-shortest', '-movflags', '+faststart', str(out / f'{name}.mp4')]
        subprocess.run(cmd, check=True)
        print('wrote', out / f'{name}.mp4')


if __name__ == '__main__':
    sys.exit(main())
