"""Records the narrator's lines with a computer-generated voice. Runs offline.

Voice: Kokoro (open model, Apache 2.0), run through the kokoro-onnx package. Needs its own small
environment so it does not disturb the simulation's packages:

    python -m venv .venv_tts
    .venv_tts/Scripts/pip install kokoro-onnx soundfile
    (put kokoro-v1.0.onnx and voices-v1.0.bin from the kokoro-onnx release page in work/tts/)
    .venv_tts/Scripts/python.exe src/make_narration.py

Writes one wav per line to work/narration/ and timing.json with the length of each line.
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from narration_script import NARRATION, ORDER, TIMING  # noqa: E402

VOICE, LANG, SPEED = 'bm_george', 'en-gb', 0.92


def trim(x, sr, thresh=0.012, pad=0.04):
    """Cut the silence before and after the words, leaving a short pad."""
    idx = np.flatnonzero(np.abs(x) > thresh)
    if len(idx) == 0:
        return x
    a, b = max(idx[0] - int(pad * sr), 0), min(idx[-1] + int(pad * sr), len(x))
    return x[a:b]


def main():
    from kokoro_onnx import Kokoro
    voice = sys.argv[1] if len(sys.argv) > 1 else VOICE
    k = Kokoro(str(ROOT / 'work' / 'tts' / 'kokoro-v1.0.onnx'), str(ROOT / 'work' / 'tts' / 'voices-v1.0.bin'))
    out = TIMING.parent
    out.mkdir(parents=True, exist_ok=True)
    timing = {}
    for name in ORDER:
        timing[name] = []
        for i, (text, _) in enumerate(NARRATION[name]):
            x, sr = k.create(text, voice=voice, speed=SPEED, lang=LANG)
            x = trim(np.asarray(x, dtype=np.float32), sr)
            f = out / f'{name}_{i}.wav'
            sf.write(str(f), x, sr)
            timing[name].append(dict(text=text, file=str(f.relative_to(ROOT)).replace('\\', '/'), seconds=round(len(x) / sr, 3),
                                     peak=round(float(np.abs(x).max()), 3)))
            print(f'{name}_{i}  {len(x) / sr:5.2f} s  peak {np.abs(x).max():.2f}  {text}')
    TIMING.write_text(json.dumps(dict(timing, _voice=voice, _speed=SPEED), indent=1), encoding='utf-8')
    print('wrote', TIMING)


if __name__ == '__main__':
    main()
