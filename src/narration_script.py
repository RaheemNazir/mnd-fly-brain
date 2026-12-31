"""The narrator's words for the film, scene by scene, and the scene lengths that follow from them.

Each line is (text, earliest start in seconds from the start of its scene, or None to follow the line before).
Numbers are written as words so the voice reads them the way a person would.
The voice is computer-generated (see make_narration.py). Nothing here imports torch, so every script can use it.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIMING = ROOT / 'work' / 'narration' / 'timing.json'
FPS = 30
GAP_S = 0.45            # pause between two lines
TAIL_S = 1.4            # quiet time after the last line of a scene

NARRATION = {
    'title': [('What happens when a brain keeps working, but can no longer reach its body?', 2.4)],
    'map': [('Our story begins in twenty twenty-four, when scientists finished mapping every neuron in the brain of a fruit fly.', 1.0),
            ('Almost one hundred and forty thousand neurons, joined by fifteen million connections.', None)],
    'senses': [('That same year, researchers turned that map into a working model.', 0.8),
               ('When its senses are switched on, activity spreads through the whole brain,', None),
               ('and every spark you see is a single neuron firing.', None)],
    'wayout': [('In twenty twenty-six, we asked that model a question of our own.', 0.8),
               ('Of all those neurons, only a small group carries the brain\'s orders down to the body.', None),
               ('About fourteen hundred cells, just one percent of the brain.', None)],
    'pattern': [('Motor neuron disease damages the nerve cells that control movement.', 0.8),
                ('So that is the damage we gave our model. Not the disease itself, only its pattern.', None)],
    'damage': [('We silenced those cells, ten percent at a time,', 0.8),
               ('while a second brain stayed healthy beside it.', None),
               ('At first, almost nothing happens. Inside, the brain carries on, and its activity barely changes.', 9.0),
               ('But listen at the output, and the message is fading, until nothing gets out at all.', 14.5)],
    'body': [('Then we gave each brain a body, a physics model of a real fly.', 0.8),
             ('Both receive the same senses. But as the damage grows, one fly slows, and drifts off course.', 6.0),
             ('Here, the legs follow a simple rule that we set, based on the brain\'s activity.', 13.0),
             ('And then it stops. Its brain is still firing, but the legs never hear it.', 20.9)],
    'sugar': [('And a drop of sugar makes a healthy fly reach out to feed.', 0.8),
              ('But once its feeding neuron is silenced, nothing moves.', 5.4)],
    'control': [('So was it simply because neurons were removed?', 0.8),
                ('To find out, we silenced the same number at random, and nothing broke.', None),
                ('What matters is where the damage falls.', None)],
    'close': [('The brain still knew.', 1.2),
              ('The body never heard it.', None)],
    'open': [('The method, the code and the data are open, for anyone to test.', 0.8)],
    'outro': [('This is a computer model built on insect wiring. It is not a clinical tool, and it makes no claims '
               'about human disease.', 1.0)],
}

# Shortest length of each scene in film frames. A scene grows if its narration needs longer.
# The body scene is tied to the length of the fly clips (750 frames after a lead of 54), so it has a shorter tail.
MIN_FRAMES = {'title': 240, 'map': 300, 'senses': 300, 'wayout': 330, 'pattern': 270, 'damage': 660, 'body': 804,
              'sugar': 300, 'control': 270, 'close': 180, 'open': 180, 'outro': 390}
TAILS = {'body': 0.8}
ORDER = ['title', 'map', 'senses', 'wayout', 'pattern', 'damage', 'body', 'sugar', 'control', 'close', 'open', 'outro']


def schedule():
    """Returns (scenes, lines): scenes = [(name, frames)], lines[name] = [(start_frame, end_frame, wav path)].

    Needs work/narration/timing.json, written by make_narration.py.
    """
    dur = json.loads(TIMING.read_text(encoding='utf-8'))
    scenes, lines = [], {}
    for name in ORDER:
        t, out = 0.0, []
        for k, (text, at) in enumerate(NARRATION[name]):
            d = dur[name][k]
            assert d['text'] == text, f'narration for {name} line {k} is out of date: run make_narration.py'
            start = max(t, at if at is not None else 0.0)
            out.append((int(round(start * FPS)), int(round((start + d['seconds']) * FPS)), str(ROOT / d['file'])))
            t = start + d['seconds'] + GAP_S
        need = int(round((t - GAP_S + TAILS.get(name, TAIL_S)) * FPS))
        scenes.append((name, max(MIN_FRAMES[name], need)))
        lines[name] = out
    return scenes, lines


# Neighbouring scenes overlap by this many frames: the old one leaves while the new one arrives.
XFADE = 18


def starts(scenes):
    """Film frame at which each scene begins, and the film's total length, with the overlaps taken off."""
    out, s = {}, 0
    for i, (name, n) in enumerate(scenes):
        out[name] = s
        s += n - XFADE
    return out, s + XFADE


if __name__ == '__main__':
    sc, ln = schedule()
    for name, n in sc:
        print(f'{name:8s} {n:4d} frames  {n / FPS:5.1f} s   lines at ' + ', '.join(f'{a / FPS:.1f}-{b / FPS:.1f}' for a, b, _ in ln[name]))
    tot = starts(sc)[1]
    print(f'total {tot} frames, {tot / FPS:.1f} s')
