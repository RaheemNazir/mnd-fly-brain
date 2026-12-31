"""Sound for the film: the narrator's voice over a quiet background made from the simulated brain activity.

The background has no instruments, no notes and no melody. Three layers of shaped noise:
  bed     a low, stormy room tone that is always there
  rain    a very quiet, fine crackle whose loudness follows the number of spikes in the whole brain
  ticks   soft single clicks whose rate follows the spikes of the OUTPUT neurons in the damaged brain,
          so they thin out and stop as the output is silenced while the rain carries on
The voice (work/narration/*.wav, made by make_narration.py) sits on top, and the background dips a little
while it speaks.

Input:  work/film_env.npz (written by `make_mnd_film.py --env`) and the narration timing
Output: results/video/mnd_film_sound.wav and mnd_film_captions.srt, then the sound is added to the silent films:
        results/video/mnd_film_16x9.mp4 and mnd_film_4x5.mp4
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from narration_script import NARRATION, schedule  # noqa: E402

SR = 44100
WRITTEN = [('In twenty twenty-four', 'In 2024'), ('In twenty twenty-six', 'In 2026'), ('Almost one hundred and forty thousand', 'Almost 140,000'),
           ('fifteen million', '15 million'), ('About fourteen hundred', 'About 1,400'), ('One percent', '1%'), ('ten percent', '10%')]
db = lambda v: 10 ** (v / 20.0)
rms = lambda x: float(np.sqrt((x ** 2).mean()) + 1e-12)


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
    # bed: low, stormy room tone, a little wider in stereo, swelling slowly
    for ch, seed in ((L, 1), (R, 2)):
        b = band(np.cumsum(np.random.default_rng(seed).standard_normal(n)) * 0.01, 40, 260)
        b *= 0.75 + 0.25 * np.sin(2 * np.pi * t / 11.0 + seed)
        ch += db(-29) * b / rms(b)
    # rain: many tiny grains, one per group of spikes. Kept very quiet: it should be noticed, not listened to.
    active = inside > 0.5
    for ch, seed in ((L, 3), (R, 4)):
        g = (np.random.default_rng(seed).random(n) < 0.035 * np.clip(inside, 0, 1.3)).astype(float)
        g *= np.random.default_rng(seed + 10).uniform(0.3, 1.0, n)
        k = np.exp(-np.arange(int(0.0015 * SR)) / (0.0004 * SR))
        r = band(signal.fftconvolve(g, k, mode='same'), 1200, 4200)
        ch += db(-43) * r / rms(r[active] if active.any() else r)
    # ticks: soft single clicks from the output neurons, placed left or right at random
    hits = np.flatnonzero(rng.random(n) < (45.0 / SR) * np.clip(outp, 0, 1.5))
    k_len = int(0.02 * SR)
    for h in hits:
        m = min(k_len, n - h)
        grain = rng.standard_normal(m) * np.exp(-np.arange(m) / (0.0035 * SR))
        grain = band(grain, 700, 2000)
        pan, amp = rng.uniform(0.15, 0.85), rng.uniform(0.03, 0.07)
        L[h:h + m] += amp * (1 - pan) * grain
        R[h:h + m] += amp * pan * grain

    # the narrator: every line at the same loudness, in the centre
    scenes, lines = schedule()
    voice, caps, start = np.zeros(n), [], 0
    for name, k in scenes:
        for (a, b, path), (text, _) in zip(lines[name], NARRATION[name]):
            sr, x = wavfile.read(path)
            x = x.astype(np.float64) / (32768.0 if x.dtype == np.int16 else 1.0)
            x = signal.resample_poly(x, SR, sr)
            x = band(x, 70, None)
            x *= db(-16.5) / rms(x[np.abs(x) > 0.02 * np.abs(x).max()])
            i0 = int((start + a) / fps * SR)
            m = min(len(x), n - i0)
            voice[i0:i0 + m] += x[:m]
            for spoken, shown in WRITTEN:                        # captions show figures, the voice reads words
                text = text.replace(spoken, shown)
            caps.append(((start + a) / fps, (start + a) / fps + len(x) / SR, text))
        start += k
    assert start == nF, f'film_env.npz has {nF} frames but the narration schedule has {start}: run make_mnd_film.py --env'
    speaking = smooth(np.clip(smooth(np.abs(voice), 30) / 0.02, 0, 1), 250)      # 0..1 while the voice is heard
    duck = 1.0 - 0.45 * np.clip(speaking, 0, 1)                                    # background dips about 5 dB under the voice

    fade = np.clip(t / 1.5, 0, 1) * np.clip((t[-1] - t) / 3.0, 0, 1)
    bg = np.stack([L, R], 1) * (fade * duck)[:, None]
    st = bg + voice[:, None]
    st = np.tanh(st / 0.8) * 0.8                                     # soft ceiling at about -2 dBFS
    out = ROOT / 'results' / 'video'
    wav = out / 'mnd_film_sound.wav'
    wavfile.write(wav, SR, (st * 32767).astype(np.int16))
    sp = np.abs(voice) > 0.01
    print(f'wrote {wav}  {n / SR:.1f} s  peak {20 * np.log10(np.abs(st).max()):.1f} dBFS  ticks {len(hits)}')
    print(f'  voice while speaking {20 * np.log10(rms(voice[sp])):.1f} dBFS   background under the voice '
          f'{20 * np.log10(rms(bg[sp])):.1f} dBFS   background between lines {20 * np.log10(rms(bg[~sp])):.1f} dBFS')
    ts = lambda v: f'{int(v // 3600):02d}:{int(v % 3600 // 60):02d}:{int(v % 60):02d},{int(round(v % 1 * 1000)) % 1000:03d}'
    (out / 'mnd_film_captions.srt').write_text(
        ''.join(f'{i + 1}\n{ts(a)} --> {ts(b)}\n{text}\n\n' for i, (a, b, text) in enumerate(caps)), encoding='utf-8')
    print('wrote', out / 'mnd_film_captions.srt', len(caps), 'lines')
    st_bg = bg
    # background loudness per scene, so the levels can be checked without listening
    a = 0
    for nme, k in zip(z['scenes'], z['lengths']):
        seg = st_bg[int(a / fps * SR):int((a + k) / fps * SR)]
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
