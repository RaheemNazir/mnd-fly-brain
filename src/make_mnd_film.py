"""The MND-type film: a walkthrough of one simulated damage pattern, brain and body.

Every flash is a simulated spike (work/video/*.npz, work/body/drive.npz). Every number on
screen is read from results/data/*.csv or from the body simulation files in work/body/.
The fly clips are rendered by make_body_clips.py (NeuroMechFly body in MuJoCo physics).

Usage:
  python make_mnd_film.py                         16:9 film  -> results/video/mnd_film_16x9.mp4
  python make_mnd_film.py --layout portrait       4:5 film   -> results/video/mnd_film_4x5.mp4
  python make_mnd_film.py --preview damage:300 body:400      stills to work/preview/
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from brainviz import BrainRenderer, project_points, trace_update  # noqa: E402
from narration_script import XFADE, schedule, starts  # noqa: E402

FPS = 30
FONT_DIR = Path('C:/Windows/Fonts')
INK, DIM, FAINT = (255, 255, 255), (200, 196, 196), (140, 134, 136)
CORAL, CYAN = (255, 138, 122), (70, 215, 255)
DISCLAIMER = ('This is a computational model using insect neural wiring. It demonstrates how different damage '
              'patterns affect network function. It is not a clinical tool and does not make claims about '
              'human disease progression.')
SHORT_NOTE = 'SIMULATED DAMAGE PATTERN IN A MODEL OF INSECT WIRING \u00b7 NOT A CLINICAL TOOL'
RENDER = dict(act_gain=0.22, t_white=6.0, t_hot=14.0, exposure=1.15, base_gain=0.8, dmg_gain=1.2, hl_gain=1.6)
SCENES, LINES = schedule()       # scene lengths follow the narration (narration_script.py)
# How each scene arrives. 'mix' keeps the picture still while one brain dissolves into the next (same subject);
# the others move the old picture out as the new one comes in from that side (new subject).
ENTER = {'map': 'mix', 'senses': 'mix', 'wayout': 'mix', 'pattern': 'mix', 'damage': 'left', 'body': 'up', 'sugar': 'left',
         'control': 'left', 'close': 'mix', 'open': 'up', 'outro': 'up'}
RED = (255, 76, 66)
BODY_LEAD, SEG = 54, 30          # film frames before the fly clips start; 20 ms brain frames per damage level
# (the fly clips show each 20 ms brain frame for two film frames: 0.3 of real speed)

_fonts = {}


def font(kind, size):
    f = {'serif': 'pala.ttf', 'italic': 'palai.ttf', 'sans': 'segoeui.ttf', 'semi': 'seguisb.ttf'}[kind]
    if (f, size) not in _fonts:
        _fonts[(f, size)] = ImageFont.truetype(str(FONT_DIR / f), size)
    return _fonts[(f, size)]


def ease(u):
    u = float(np.clip(u, 0, 1))
    return u * u * (3 - 2 * u)


def window(f, s, e, k=15):
    """0..1 fade in after s and out before e."""
    return ease((f - s) / k) * ease((e - f) / k)


class Layer:
    """Text overlay with a soft dark halo so words stay readable on top of the brain."""

    def __init__(self, size):
        self.size = size
        self.ov = Image.new('RGBA', size, (0, 0, 0, 0))
        self.dr = ImageDraw.Draw(self.ov)
        self.sh = Image.new('L', size, 0)
        self.ds = ImageDraw.Draw(self.sh)

    def text(self, xy, s, fnt, fill=INK, a=1.0, anchor='la', halo=True):
        if a <= 0.004:
            return
        self.dr.text(xy, s, font=fnt, fill=fill + (int(255 * a),), anchor=anchor)
        if halo:
            self.ds.text(xy, s, font=fnt, fill=int(255 * a), anchor=anchor, stroke_width=3)

    def spaced_width(self, s, fnt, sp):
        return sum(self.dr.textlength(ch, font=fnt) for ch in s) + sp * (len(s) - 1)

    def spaced(self, cx, y, s, fnt, fill=DIM, a=1.0, sp=4, align='c', halo=True):
        if a <= 0.004:
            return
        w = self.spaced_width(s, fnt, sp)
        x = cx - w / 2 if align == 'c' else (cx if align == 'l' else cx - w)
        for ch in s:
            self.text((x, y), ch, fnt, fill, a, halo=halo)
            x += self.dr.textlength(ch, font=fnt) + sp

    def line(self, p0, p1, fill=INK, a=1.0, width=1):
        if a > 0.004:
            self.dr.line([tuple(p0), tuple(p1)], fill=fill + (int(255 * a),), width=width)

    def dot(self, p, r=5, fill=INK, a=1.0):
        if a > 0.004:
            x, y = p
            self.dr.ellipse((x - r - 4, y - r - 4, x + r + 4, y + r + 4), outline=fill + (int(110 * a),), width=1)
            self.dr.ellipse((x - r, y - r, x + r, y + r), fill=fill + (int(255 * a),))

    def bar(self, box, frac, fill=INK, a=1.0):
        x0, y0, x1, y1 = box
        self.dr.rounded_rectangle(box, 2, fill=(255, 255, 255, int(46 * a)))
        if frac > 0:
            self.dr.rounded_rectangle((x0, y0, x0 + (x1 - x0) * float(np.clip(frac, 0, 1)), y1), 2,
                                      fill=fill + (int(255 * a),))

    def onto(self, im):
        halo = self.sh.filter(ImageFilter.GaussianBlur(9)).point(lambda v: min(255, int(v * 0.85)))
        im = Image.composite(Image.new('RGB', self.size, (0, 0, 0)), im, halo)
        return Image.alpha_composite(im.convert('RGBA'), self.ov).convert('RGB')


LAYOUTS = {
    'landscape': dict(
        W=1920, H=1080, name='mnd_film_16x9', title=62, sub=18, sp=5, title_y=872, note_y=1044, note=13,
        hero=(260, 70, 1400, 760), full=(0, 0, 1920, 900),
        pair=[(40, 190, 900, 500), (980, 190, 900, 500)], pair_head_y=150, pair_stat_y=706,
        body_brain=[(262, 20, 400, 216), (1202, 20, 400, 216)], body_clip=[(40, 350, 900, 506), (980, 350, 900, 506)],
        body_head_y=[(60, 318), (1000, 318)], body_stat_y=826,
        trio=[(30, 250, 610, 343), (655, 250, 610, 343), (1280, 250, 610, 343)], trio_head_y=205, trio_stat_y=612,
        label=28, label_sub=12, stat=52, stat_cap=12, out_w=1280),
    'portrait': dict(
        W=1080, H=1350, name='mnd_film_4x5', title=50, sub=15, sp=3, title_y=1120, note_y=1316, note=11,
        hero=(10, 250, 1060, 640), full=(0, 60, 1080, 1020),
        pair=[(90, 100, 900, 380), (90, 612, 900, 380)], pair_head_y=96, pair_stat_y=None,
        body_brain=[(20, 150, 400, 220), (20, 640, 400, 220)], body_clip=[(430, 110, 630, 354), (430, 600, 630, 354)],
        body_head_y=[(30, 104), (30, 594)], body_stat_y=None,
        trio=[(30, 120, 500, 281), (550, 120, 500, 281), (290, 560, 500, 281)], trio_head_y=None, trio_stat_y=None,
        label=24, label_sub=11, stat=42, stat_cap=11, out_w=980),
}


class Clip:
    """Reads an mp4 frame by frame (in order) and resizes it for the film."""

    def __init__(self, path, size):
        import imageio_ffmpeg
        self.path, self.size = Path(path), size
        self.ok = self.path.exists()
        self.last = Image.new('RGB', size, (0, 0, 0))
        self.i = -1
        if self.ok:
            self.gen = imageio_ffmpeg.read_frames(str(self.path))
            meta = next(self.gen)
            self.src = meta['size']
            z = np.load(self.path.with_suffix('.npz'))
            self.info = {k: z[k] for k in z.files}

    def get(self, i):
        """Frame i (clamped to the end of the clip). Must be called with non-decreasing i."""
        while self.ok and self.i < i:
            try:
                raw = next(self.gen)
            except StopIteration:
                break
            self.i += 1
            if self.i == i:
                self.last = Image.frombytes('RGB', self.src, raw).resize(self.size, Image.LANCZOS)
        return self.last

    def frame(self, j):
        """Any frame, in any order (reads the whole clip into memory the first time). For short clips."""
        if not hasattr(self, 'all'):
            import imageio_ffmpeg
            g = imageio_ffmpeg.read_frames(str(self.path))
            next(g)
            self.all = [Image.frombytes('RGB', self.src, raw).resize(self.size, Image.LANCZOS) for raw in g]
        return self.all[min(max(j, 0), len(self.all) - 1)]

    def at(self, key, i):
        v = self.info[key]
        return v[min(max(i, 0), len(v) - 1)]


class Film:
    def __init__(self, layout):
        self.L = LAYOUTS[layout]
        self.land = layout == 'landscape'
        self.W, self.H = self.L['W'], self.L['H']
        self.R = BrainRenderer()
        self.R.set_palette('voyage')
        self.dev = self.R.device
        V = ROOT / 'work' / 'video'
        z = np.load(ROOT / 'work' / 'neurons.npz', allow_pickle=True)
        self.N = len(z['ids'])
        t = lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32)).to(self.dev)
        self.out_mask = t(z['desc'] | z['motor'])
        h, m, r = np.load(V / 'healthy.npz'), np.load(V / 'motor.npz'), np.load(V / 'rand_motor.npz')
        self.fr_h, self.fr_m, self.fr_r = h['frames'][0], m['frames'], r['frames'][0]
        self.dmg_m = (~m['alive']).astype(np.float32)                 # (10, N)
        self.dmg_r = t((~r['alive'][0]).astype(np.float32))
        d = np.load(ROOT / 'work' / 'body' / 'drive.npz')
        self.walk, self.sugar_fr, self.alive_b = d['walk_frames'], d['sugar_frames'], d['alive']
        self.nL = len(d['levels'])
        self.healthy_mn9_hz = float(d['healthy_mn9']) / len(d['mn9']) / (float(d['frame_ms']) / 1000.0)   # mean of the 11 healthy runs
        self.stats = self.load_stats()
        self.zero = torch.zeros(self.N, device=self.dev)
        # anatomical label anchors (centres of point-cloud regions, micrometres)
        pc = np.load(ROOT / 'work' / 'pointcloud.npz')
        reg, side = z['region_lr'][pc['neuron']], z['side'][pc['neuron']]
        cen = lambda mask: pc['xyz'][mask].mean(0)
        self.anchor = {
            'optic': cen(reg == 'ME_R'), 'mb': cen(z['is_kc'][pc['neuron']] & (side == 'left')),
            'al': cen(reg == 'AL_R'), 'gng': cen(reg == 'GNG'),
            'out': cen((z['desc'] | z['motor'])[pc['neuron']]),
        }
        st, self.total = starts(SCENES)
        self.starts = {nme: (st[nme], n) for nme, n in SCENES}
        self.clips = {}
        self.env, self.env_only = (0.0, 0.0), False
        sc = lambda b: min(b[2] / float(self.R.extent[0] + 40), b[3] / float(self.R.extent[1] + 30))
        self.Z = sc(self.L['hero']) / sc(self.L['full'])           # zoom that makes the full-frame brain the size of the old hero box
        self.set_cam(0)
        self._edge = {}

    def load_stats(self):
        d = ROOT / 'results' / 'data'
        v = pd.read_csv(d / 'decoding_accuracy_variants.csv')
        v = v[(v.reader == 'fixed reader')]
        n = pd.read_csv(d / 'network_activity.csv')
        n = n[n.stim == 'all_senses']
        b = pd.read_csv(d / 'body_drive_by_level.csv')
        st = {'act': {0.0: 1.0}, 'in': {0.0: 1.0}, 'out': {0.0: 1.0}, 'rand': {}}
        for lv in np.round(np.arange(0.1, 1.01, 0.1), 1):
            q = lambda pat, rf: float(v[(v.pattern == pat) & (v.read_from == rf) & np.isclose(v.damage_level, lv)].accuracy.iloc[0])
            st['in'][lv], st['out'][lv] = q('motor', 'inside the brain'), q('motor', 'output neurons')
            st['act'][lv] = float(n[(n.pattern == 'motor') & np.isclose(n.level, lv)].activity_ratio.iloc[0])
        st['rand'] = dict(acc=float(v[(v.pattern == 'rand_motor') & (v.read_from == 'output neurons') & np.isclose(v.damage_level, 1.0)].accuracy.iloc[0]),
                          act=float(n[(n.pattern == 'rand_motor') & np.isclose(n.level, 1.0)].activity_ratio.iloc[0]))
        st['body'] = b
        return st

    # ------------------------------------------------------------------ helpers
    def set_cam(self, F, yaw=None, pitch=None, look=None):
        """The camera for this frame. With nothing given it sways slowly, so no picture ever sits still."""
        self.cam = dict(yaw=0.42 * np.sin(2 * np.pi * F / (FPS * 13.0)) if yaw is None else yaw,
                        pitch=0.13 + 0.06 * np.sin(2 * np.pi * F / (FPS * 9.0)) if pitch is None else pitch, look=look)

    def ln(self, scene, k):
        """Film frame (inside its scene) at which narration line k starts."""
        return LINES[scene][k][0]

    def edge(self, w, h, k):
        if (w, h, k) not in self._edge:
            ax = lambda m: (torch.minimum(torch.arange(m, device=self.dev), torch.arange(m - 1, -1, -1, device=self.dev)) / k).clamp(0, 1)
            e = ax(h)[:, None] * ax(w)[None, :]
            self._edge[(w, h, k)] = (e * e * (3 - 2 * e)).unsqueeze(2)
        return self._edge[(w, h, k)]

    def cnt(self, arr):
        return torch.from_numpy(arr.astype(np.float32)).to(self.dev)

    def canvas(self):
        return torch.zeros((self.H, self.W, 3), device=self.dev)

    def paste(self, canvas, img, box, a=1.0):
        x, y, w, h = box
        canvas[y:y + h, x:x + w] = torch.maximum(canvas[y:y + h, x:x + w], img * a)

    def brain(self, canvas, box, a=1.0, zoom=1.0, feather=0, **kw):
        x, y, w, h = box
        img = self.R.render(w, h, zoom=zoom, **self.cam, **{**RENDER, **kw})
        if feather:                                               # fade out towards the box edges, so a close-up has no hard cut
            img = img * self.edge(w, h, feather)
        self.paste(canvas, img, box, a)

    def to_pil(self, canvas):
        return Image.fromarray((canvas.clamp(0, 1) * 255).byte().cpu().numpy(), 'RGB')

    def title(self, ly, text, sub, a, y=None):
        y = self.L['title_y'] if y is None else y
        ts = self.L['title']
        ft = font('italic', ts)
        lines = [text]
        if ly.dr.textlength(text, font=ft) > self.W - 80:
            words = text.split()
            best = min(range(1, len(words)), key=lambda i: abs(len(' '.join(words[:i])) - len(' '.join(words[i:]))))
            lines = [' '.join(words[:best]), ' '.join(words[best:])]
        yy = y - (len(lines) - 1) * (ts + 6)
        for ln in lines:
            ly.text((self.W / 2, yy), ln, ft, INK, a, anchor='ma')
            yy += ts + 6
        if sub:
            fs = font('semi', self.L['sub'])
            parts, cur, rows = sub.split(' \u00b7 '), '', []
            for p in parts:
                tcur = (cur + ' \u00b7 ' + p) if cur else p
                if ly.spaced_width(tcur, fs, self.L['sp']) > self.W - 70 and cur:
                    rows.append(cur)
                    cur = p
                else:
                    cur = tcur
            rows.append(cur)
            for i, rw in enumerate(rows):
                ly.spaced(self.W / 2, yy + 18 + i * (self.L['sub'] + 12), rw, fs, DIM, a, sp=self.L['sp'])

    def cues(self, ly, f, cues):
        for s, e, text, sub in cues:
            a = window(f, s, e)
            if a > 0:
                self.title(ly, text, sub, a)

    def note(self, ly, a=1.0):
        ly.spaced(self.W / 2, self.L['note_y'], SHORT_NOTE, font('sans', self.L['note']), FAINT, a, sp=2, halo=False)

    def label(self, ly, p, name, sub, off, a, color=INK):
        """Name with a leader line to a point on the brain, Inner Voyage style."""
        if a <= 0:
            return
        x, y = float(p[0]), float(p[1])
        lx, lyy = x + off[0], y + off[1]
        ly.line((x, y), (lx, lyy), INK, 0.55 * a)
        ly.dot((x, y), 4, color, a)
        right = off[0] >= 0
        fn, fsb = font('italic', self.L['label']), font('semi', self.L['label_sub'])
        tx = lx + (10 if right else -10)
        ly.text((tx, lyy - self.L['label'] * 0.62), name, fn, INK, a, anchor='la' if right else 'ra')
        ly.spaced(tx, lyy + self.L['label'] * 0.55, sub, fsb, DIM, a, sp=3, align='l' if right else 'r')

    def stat(self, ly, cx, y, value, cap, a=1.0, color=INK, align='c'):
        ly.text((cx, y), value, font('italic', self.L['stat']), color, a, anchor={'c': 'ma', 'l': 'la', 'r': 'ra'}[align])
        ly.spaced(cx, y + self.L['stat'] + 8, cap, font('semi', self.L['stat_cap']), DIM, a, sp=3, align=align)

    def head(self, ly, x, y, name, sub, a=1.0, align='c'):
        ly.text((x, y), name, font('italic', self.L['label'] + 4), INK, a, anchor={'c': 'ma', 'l': 'la'}[align])
        ly.spaced(x, y + self.L['label'] + 12, sub, font('semi', self.L['label_sub']), DIM, a, sp=3, align=align)

    def finish(self, canvas, ly, fade=1.0):
        im = self.to_pil(canvas * fade)
        return ly.onto(im)

    def pt(self, key, box, zoom=1.0):
        x, y, w, h = box
        p = project_points(self.R, [self.anchor[key]], w, h, zoom=zoom, **self.cam)[0]
        return p[0] + x, p[1] + y

    def mark(self, x, scale=1.0):
        """Remember how many spikes this frame shows (whole brain, output neurons): the sound is built from it."""
        self.env = (float(x.sum()) * scale, float((x * self.out_mask).sum()) * scale)
        return x

    def healthy_frame(self, i):
        """Healthy 'all senses' spikes in 5 ms frames. First pass plays the onset, then the steady part loops."""
        n = self.fr_h.shape[0]
        return self.cnt(self.fr_h[i if i < n else 40 + (i - n) % (n - 40)])

    # ------------------------------------------------------------------ scenes
    def sc_title(self, f, n, F, draw):
        if not draw:
            return None
        a = window(f, 0, n, 25)
        u = f / n
        self.set_cam(F, yaw=-0.80 + 1.15 * u, pitch=0.18)
        c = self.canvas()
        self.brain(c, self.L['full'], a=0.62 * a, zoom=self.Z * (0.92 + 0.20 * u), base_gain=1.15, feather=80)
        ly = Layer((self.W, self.H))
        cy = self.H * 0.42
        t0 = self.ln('title', 0)
        a1 = window(f, 12, n, 30)
        if self.land:
            ly.spaced(self.W / 2 + 9, cy - 120, 'MOTOR NEURON DISEASE', font('serif', 86), INK, a1, sp=18)
        else:
            ly.spaced(self.W / 2 + 8, cy - 190, 'MOTOR NEURON', font('serif', 72), INK, a1, sp=16)
            ly.spaced(self.W / 2 + 8, cy - 100, 'DISEASE', font('serif', 72), INK, a1, sp=16)
        ly.spaced(self.W / 2, cy + 8, 'ITS DAMAGE PATTERN \u00b7 SIMULATED IN A FRUIT FLY\u2019S BRAIN', font('semi', self.L['sub']), CORAL,
                  window(f, 40, n, 30), sp=self.L['sp'])
        self.title(ly, 'What happens when a brain keeps working, but can no longer reach its body?', None,
                   window(f, t0 - 6, n, 30), y=cy + (190 if self.land else 230))
        self.note(ly, a)
        return self.finish(c, ly)

    def sc_map(self, f, n, F, draw):
        if not draw:
            return None
        a = window(f, 0, n, 20)
        self.set_cam(F, yaw=-0.4 + 2 * np.pi * f / n, pitch=0.20)           # one full turn around the brain
        c = self.canvas()
        self.brain(c, self.L['full'], a=a, zoom=self.Z * (0.94 + 0.12 * np.sin(np.pi * f / n)), base_gain=1.0, exposure=1.05,
                   feather=80)
        ly = Layer((self.W, self.H))
        t1 = self.ln('map', 1)
        self.cues(ly, f, [(10, t1 - 6, 'Every neuron of a fruit fly\u2019s brain, mapped', '2024 \u00b7 THE FLYWIRE PROJECT'),
                          (t1, n, '138,639 neurons, 15 million connections', None)])
        self.note(ly, a)
        return self.finish(c, ly)

    def sc_senses(self, f, n, F, draw):
        t1, t2 = self.ln('senses', 1), self.ln('senses', 2)
        if f == 0:
            self.tr = self.zero.clone()
        if f >= t1:                                               # the senses come on as the narrator says so
            self.tr = trace_update(self.tr, self.mark(self.healthy_frame(f - t1)))
        if not draw:
            return None
        a = window(f, 0, n, 20)
        c = self.canvas()
        self.brain(c, self.L['full'], a=a, trace=self.tr, zoom=self.Z * (0.92 + 0.22 * f / n), feather=80)
        ly = Layer((self.W, self.H))
        self.cues(ly, f, [(10, t1 - 6, 'Then a model brought the wiring to life', '2024 \u00b7 SHIU AND COLLEAGUES \u00b7 NATURE'),
                          (t1, t2 - 6, 'Senses on', 'SIGHT \u00b7 SMELL \u00b7 TOUCH \u00b7 TASTE'),
                          (t2, n, 'Every spark is one neuron firing', None)])
        self.note(ly, a)
        return self.finish(c, ly)

    def out_look(self, u):
        return tuple(float(v) * u for v in (self.anchor['out'] - self.R.center))

    def warm(self):
        self.tr = self.zero.clone()
        for i in range(60):                                       # arrive with the brain already active
            self.tr = trace_update(self.tr, self.healthy_frame(60 + i))

    def sc_wayout(self, f, n, F, draw):
        t1, t2 = self.ln('wayout', 1), self.ln('wayout', 2)
        if f == 0:
            self.warm()
        self.tr = trace_update(self.tr, self.mark(self.healthy_frame(120 + f)))
        if not draw:
            return None
        a = window(f, 0, n, 20)
        u = ease((f - t1) / 100)                                  # the camera closes in on the output neurons
        self.set_cam(F, look=self.out_look(u))
        c = self.canvas()
        box = self.L['full']
        z = self.Z * (1.0 + 0.62 * u + 0.12 * f / n)
        self.brain(c, box, a=a, trace=self.tr, zoom=z, hl=self.out_mask * u, hl_only=0.88 * ease((f - t1 - 25) / 80), hl_gain=2.2,
                   feather=80)
        ly = Layer((self.W, self.H))
        k = 1.0 if self.land else 0.62
        self.label(ly, self.pt('out', box, z), 'Output neurons', '1,409 CELLS \u00b7 1% OF THE BRAIN', (330 * k, -170 * k),
                   window(f, t2 - 5, n - 10), CYAN)
        self.cues(ly, f, [(10, t1 - 6, 'In 2026, we asked the model a new question', None),
                          (t1, n, 'Only these neurons carry orders to the body', None)])
        self.note(ly, a)
        return self.finish(c, ly)

    def sc_pattern(self, f, n, F, draw):
        t1 = self.ln('pattern', 1)
        step = 14
        g = f - t1 - 10
        lv = int(np.clip(g // step + 1, 0, 10)) if g >= 0 else 0  # damage level shown, 0..10
        if f == 0:
            self.warm()
        x = self.healthy_frame(180 + f)
        d = torch.from_numpy(self.dmg_m[lv - 1]).to(self.dev) if lv > 0 else None
        if d is not None:
            x = x * (1 - d)                                       # silenced neurons do not fire
        self.tr = trace_update(self.tr, self.mark(x))
        if not draw:
            return None
        a = window(f, 0, n, 20)
        self.set_cam(F, yaw=0.35 + 2 * np.pi * f / n, pitch=0.22, look=self.out_look(1.0))   # one turn around the output neurons
        dmg = None
        if d is not None:
            d_prev = torch.from_numpy(self.dmg_m[lv - 2]).to(self.dev) if lv > 1 else torch.zeros_like(d)
            sf = g - (lv - 1) * step
            dmg = d + 4.0 * float(np.exp(-sf / 4.0)) * (d - d_prev)
        c = self.canvas()
        self.brain(c, self.L['full'], a=a, trace=self.tr, zoom=self.Z * (1.74 + 0.10 * f / n), hl=self.out_mask, hl_only=0.88,
                   hl_gain=2.2, dmg=dmg, dmg_gain=2.2, feather=80)
        ly = Layer((self.W, self.H))
        self.cues(ly, f, [(10, t1 - 6, 'Motor neuron disease damages the cells that control movement', None),
                          (t1, n, 'We simulated that damage pattern', 'ONLY THE PATTERN \u00b7 NOT THE DISEASE ITSELF')])
        self.note(ly, a)
        return self.finish(c, ly)

    def sc_damage(self, f, n, F, draw):
        per = 60
        li = min(f // per, 10)                                    # 0 = both healthy, 1..10 = 10%..100%
        sf = f - li * per
        t2, t3 = self.ln('damage', 2), self.ln('damage', 3)
        if f == 0:
            self.trA, self.trB = self.zero.clone(), self.zero.clone()
        self.trA = trace_update(self.trA, self.healthy_frame(f))
        if li == 0:
            self.trB = trace_update(self.trB, self.mark(self.healthy_frame(f)))
        else:
            if sf == 0:
                self.trB = self.trB * 0.25                         # a new run starts at each level
            self.trB = trace_update(self.trB, self.mark(self.cnt(self.fr_m[li - 1][sf if sf < 60 else 20 + (sf - 20) % 40])))
        if not draw:
            return None
        a = window(f, 0, n, 20)
        lv = round(li / 10, 1)
        c = self.canvas()
        bA, bB = self.L['pair']
        self.brain(c, bA, a=a, trace=self.trA, hl=self.out_mask, hl_gain=3.4)
        dmg = None
        if li > 0:
            d_now = torch.from_numpy(self.dmg_m[li - 1]).to(self.dev)
            d_prev = torch.from_numpy(self.dmg_m[li - 2]).to(self.dev) if li > 1 else torch.zeros_like(d_now)
            dmg = d_now + 5.0 * float(np.exp(-sf / 8.0)) * (d_now - d_prev)
        self.brain(c, bB, a=a, trace=self.trB, hl=self.out_mask, dmg=dmg, hl_gain=3.4)
        ly = Layer((self.W, self.H))
        st = self.stats
        pct = lambda v: f'{v * 100:.0f}%'
        out_col = RED if st['out'][lv] < 0.5 else INK
        # only the damaged brain carries numbers, and the ones the narrator is talking about are the bright ones
        lo = 0.45
        e_in = lo + (1 - lo) * (ease((f - t2) / 20) - ease((f - t3) / 20))
        e_out = lo + (1 - lo) * ease((f - t3) / 20)
        for box, nm, sb in ((bA, 'Healthy brain', 'NOTHING REMOVED'),
                            (bB, 'MND-type damage', f'{li * 10}% OF THE OUTPUT NEURONS SILENCED')):
            x, y, w, h = box
            if self.land:
                self.head(ly, x + w / 2, self.L['pair_head_y'] - 40, nm, sb, a)
            else:
                self.head(ly, x + 10, y - 14, nm, sb, a, align='l')
        x, y, w, h = bB
        vals = ((pct(st['act'][lv]), 'BRAIN ACTIVITY', INK, e_in), (pct(st['in'][lv]), 'READ FROM INSIDE', INK, e_in),
                (pct(st['out'][lv]), 'READ FROM THE OUTPUT', out_col, e_out))
        for j, (val, cap, col, e) in enumerate(vals):
            if self.land:
                self.stat(ly, x + w * (0.2 + 0.3 * j), self.L['pair_stat_y'], val, cap, a * e, col)
            else:
                self.stat(ly, x + w * (0.18 + 0.32 * j), y + h + 6, val, cap, a * e, col)
        # a red frame on what is being damaged, and later on the one number that it changes
        if li > 0:
            px, py = self.pt('out', bB)
            bw, bh = w * (0.30 if self.land else 0.27), h * (0.50 if self.land else 0.56)
            k = ease((f - per) / 14)
            g = 1.0 + 0.25 * (1 - k)                                    # the frame closes in on its target
            r0 = (px - bw / 2 * g, py - bh * 0.42 * g, px + bw / 2 * g, py + bh * 0.58 * g)
            ly.dr.rounded_rectangle(r0, radius=10, outline=RED + (int(255 * a * k),), width=3)
            ly.spaced(r0[0] + 2, r0[1] - (36 if self.land else 30), f'{li * 10}% SILENCED', font('semi', 22 if self.land else 18), RED,
                      a * k, sp=4, align='l')
            k3 = ease((f - t3) / 16)
            if k3 > 0:
                fs_, fc_ = font('italic', self.L['stat']), font('semi', self.L['stat_cap'])
                cx3 = x + w * ((0.2 + 0.3 * 2) if self.land else (0.18 + 0.32 * 2))
                y3 = self.L['pair_stat_y'] if self.land else y + h + 6
                half = max(ly.spaced_width('READ FROM THE OUTPUT', fc_, 3), ly.dr.textlength('100%', font=fs_)) / 2 + 22
                g3 = 1.0 + 0.25 * (1 - k3)
                r3 = (cx3 - half * g3, y3 - 14 * g3, cx3 + half * g3, y3 + self.L['stat'] + 8 + self.L['stat_cap'] + 22 * g3)
                ly.dr.rounded_rectangle(r3, radius=10, outline=RED + (int(255 * a * k3),), width=3)
                ly.dr.line((px, r0[3], px, r0[3] + 14, cx3, r3[1] - 14, cx3, r3[1]), fill=RED + (int(150 * a * k3),), width=2)
        self.cues(ly, f, [(10, t2 - 8, 'Silenced, ten percent at a time', 'CYAN = OUTPUT NEURONS STILL WORKING'),
                          (t2, t3 - 8, 'Inside, the brain carries on', None),
                          (t3, n, 'At the output, the message fades',
                           'READ = HOW OFTEN THE STIMULUS IS NAMED CORRECTLY \u00b7 14% IS PURE GUESSING')])
        self.note(ly, a)
        return self.finish(c, ly)

    def get_clip(self, name, size):
        key = (name, size)
        if key not in self.clips:
            self.clips[key] = Clip(ROOT / 'work' / 'body' / f'{name}.mp4', size)
        return self.clips[key]

    def sc_body(self, f, n, F, draw):
        i = max(f - BODY_LEAD, 0)                                  # frame inside the fly clips
        bf = i // 2                                                # 20 ms brain frame
        li = min(bf // SEG, self.nL - 1)
        sf = 5 + (bf - li * SEG if bf < self.nL * SEG else (bf - self.nL * SEG) % SEG)   # first 100 ms of each run skipped
        t1 = self.ln('body', 1)
        if f == 0:
            self.trA, self.trB = self.zero.clone(), self.zero.clone()
        hrow = self.nL + (li if bf < self.nL * SEG else 0)
        self.trA = self.trA * 0.74 + 0.325 * self.cnt(self.walk[hrow][sf])
        self.trB = self.trB * 0.74 + 0.325 * self.mark(self.cnt(self.walk[li][sf]), 0.25)
        if self.env_only:
            return None
        cl = [self.get_clip('walk_healthy', self.L['body_clip'][0][2:]), self.get_clip('walk_damaged', self.L['body_clip'][1][2:])]
        ims = [cl[0].get(i), cl[1].get(i)]
        if not draw:
            return None
        a = window(f, 0, n, 20)
        c = self.canvas()
        dmg = torch.from_numpy((~self.alive_b[li]).astype(np.float32)).to(self.dev) if li > 0 else None
        self.brain(c, self.L['body_brain'][0], a=a, trace=self.trA, hl=self.out_mask, zoom=1.05, hl_gain=3.4)
        self.brain(c, self.L['body_brain'][1], a=a, trace=self.trB, hl=self.out_mask, dmg=dmg, zoom=1.05, hl_gain=3.4)
        im = self.to_pil(c)
        for k in range(2):
            x, y, w, h = self.L['body_clip'][k]
            if cl[k].ok:
                fr = ims[k] if a >= 1 else Image.eval(ims[k], lambda v: int(v * a))
                im.paste(fr, (x, y))
        ly = Layer((self.W, self.H))
        for k, (nm, sb) in enumerate((('Healthy brain', 'NOTHING REMOVED'), ('MND-type damage', f'{li * 10}% OF OUTPUT SILENCED'))):
            x, y, w, h = self.L['body_clip'][k]
            bx, by, bw, bh = self.L['body_brain'][k]
            if self.land:
                self.head(ly, x + 10, by + 70, nm, sb, a, align='l')
            else:
                self.head(ly, bx + 10, by - 46, nm, sb, a, align='l')
            if cl[k].ok:
                dl, dr_ = cl[k].at('drive', i)
                v = (float(dl) + float(dr_)) / 2
                dist = float(cl[k].at('dist_mm', i))
                sx = x + w - 20 if self.land else bx + bw - 6
                sy = by + 40 if self.land else by + bh + 12
                fs, fi = font('semi', self.L['stat_cap']), font('italic', self.L['stat'] - 14)
                ly.spaced(sx, sy, 'SIGNAL REACHING THE LEGS', fs, DIM, a, sp=3, align='r')
                yy = sy + 30
                ly.bar((sx - 260, yy, sx - 72, yy + 8), v, CYAN if k == 0 or v > 0.02 else CORAL, a)
                ly.text((sx, yy - 10), f'{v * 100:.0f}%', font('semi', self.L['stat_cap'] + 6), INK, a, anchor='ra')
                ly.text((sx, sy + 62), f'{dist:.1f} mm', fi, INK, a, anchor='ra')
                ly.spaced(sx, sy + 62 + self.L['stat'] - 6, 'WALKED SO FAR', fs, DIM, a, sp=3, align='r')
        if cl[0].ok and cl[1].ok and self.land:
            self.path_map(ly, cl, i, a * ease((f - t1) / 30))
        t2, t3 = self.ln('body', 2), self.ln('body', 3)
        self.cues(ly, f, [(8, t1 - 8, 'Each brain gets a body', 'NEUROMECHFLY \u00b7 A PHYSICS MODEL OF A REAL FLY'),
                          (t1, t2 - 8, 'Same senses in. Less and less comes out.', None),
                          (t2, t3 - 8, 'The brain-to-leg link is a rule we set', 'AN ILLUSTRATION \u00b7 NOT MEASURED BIOLOGY'),
                          (t3, n, 'The brain is still firing. The legs never hear it.', None)])
        self.note(ly, a)
        return ly.onto(im)

    def path_map(self, ly, cl, i, a):
        """Both flies' paths from above (positions recorded by the physics run), between the two brains."""
        if a <= 0.004:
            return
        x0, y0, w, h = 330, 262, 1260, 66
        if not hasattr(self, 'paths'):                           # one stride of averaging takes out the body sway
            sm = lambda v: np.convolve(np.pad(v, 4, mode='edge'), np.ones(9) / 9, mode='valid')
            self.paths = [np.stack([sm(c_.info['xy'][:, 0]), sm(c_.info['xy'][:, 1])], 1) for c_ in cl]
        pts = [p_[:min(i, len(p_) - 1) + 1] for p_ in self.paths]
        allp = np.concatenate(self.paths)
        lo, hi = allp.min(0), allp.max(0)
        sc = min(w / max(hi[0] - lo[0], 1e-6), h / max(hi[1] - lo[1], 1e-6))
        cy = (lo[1] + hi[1]) / 2
        to = lambda p: (x0 + (p[0] - lo[0]) * sc, y0 + h / 2 - (p[1] - cy) * sc)
        fs = font('semi', self.L['stat_cap'])
        ly.spaced(x0 - 24, y0 + h / 2 - 16, 'PATHS FROM ABOVE', fs, DIM, a, sp=3, align='r')
        ly.spaced(x0 - 24, y0 + h / 2 + 4, 'WHITE HEALTHY \u00b7 CORAL DAMAGED', font('semi', self.L['stat_cap'] - 1), FAINT, a, sp=2, align='r')
        for p, col in zip(pts, (INK, CORAL)):
            q = [to(v) for v in p[::2]]
            if len(q) > 1:
                ly.dr.line(q, fill=col + (int(220 * a),), width=2)
            ly.dot(to(p[-1]), 3, col, a)
        xr = x0 + w + 28
        ly.line((xr, y0 + h / 2 + 12), (xr + 10.0 * sc, y0 + h / 2 + 12), DIM, a)
        ly.spaced(xr, y0 + h / 2 - 10, '10 MM', fs, DIM, a, sp=3, align='l')

    def sc_sugar(self, f, n, F, draw):
        if self.env_only:
            return None
        names = [('sugar_healthy', 'Healthy brain'), ('sugar_40', 'MND-type damage \u00b7 40%'), ('sugar_80', 'MND-type damage \u00b7 80%')]
        cl = [self.get_clip(nm, self.L['trio'][k][2:]) for k, (nm, _) in enumerate(names)]
        if not draw:
            return None
        # the 4 second test plays twice, so the picture never sits still for long
        j = min(f, 119) if f < 150 else min(f - 150, 119)
        dip = 1.0 - window(f, 138, 162, 10) if 138 <= f <= 162 else 1.0
        a = window(f, 0, n, 20) * dip
        im = Image.new('RGB', (self.W, self.H), (0, 0, 0))
        ly = Layer((self.W, self.H))
        a_t = window(f, 0, n, 20)
        for k, (nm, head) in enumerate(names):
            x, y, w, h = self.L['trio'][k]
            if cl[k].ok:
                fr = cl[k].frame(j)
                im.paste(fr if a >= 1 else Image.eval(fr, lambda v: int(v * a)), (x, y))
            ext = float(cl[k].at('proboscis', j)) if cl[k].ok else 0.0
            self.head(ly, x + w / 2, y - (58 if self.land else 60), head, 'SUGAR ON THE TONGUE', a_t)
            self.stat(ly, x + w / 2, y + h + 14, f'{ext * 100:.0f}%', 'MOUTH EXTENSION', a_t, CORAL if k == 2 else INK)
        t1 = self.ln('sugar', 1)
        self.cues(ly, f, [(8, t1 - 8, 'A drop of sugar on the tongue', None),
                          (t1, n, 'Feeding neuron silenced: nothing moves', 'IN THIS RUN IT WAS LOST AT THE 80% STEP')])
        self.note(ly, a_t)
        return ly.onto(im)

    def sc_control(self, f, n, F, draw):
        t1, t2 = self.ln('control', 1), self.ln('control', 2)
        if f == 0:
            self.warm()
        if f < t1:
            x = self.healthy_frame(120 + f)
        else:
            g, nfr = f - t1, self.fr_r.shape[0]
            x = self.cnt(self.fr_r[40 + g % (nfr - 40)])
        self.tr = trace_update(self.tr, self.mark(x))
        if not draw:
            return None
        a = window(f, 0, n, 20)
        self.set_cam(F, yaw=-0.7 + 1.5 * f / n, pitch=0.18)
        c = self.canvas()
        dmg = self.dmg_r * (1.0 + 7.0 * float(np.exp(-(f - t1) / 25.0))) if f >= t1 else None
        self.brain(c, self.L['full'], a=a, trace=self.tr, dmg=dmg, dmg_gain=6.0, zoom=self.Z * (0.86 + 0.08 * f / n), feather=80)
        ly = Layer((self.W, self.H))
        r = self.stats['rand']
        y = self.L['title_y'] - (165 if self.land else 215)
        for j, (val, cap) in enumerate(((f'{r["acc"] * 100:.0f}%', 'READ FROM THE OUTPUT'), (f'{r["act"] * 100:.0f}%', 'BRAIN ACTIVITY'))):
            self.stat(ly, self.W * (0.36 + 0.28 * j), y, val, cap, window(f, t1 + 60, n))
        self.cues(ly, f, [(8, t1 - 8, 'Only because neurons were removed?', None),
                          (t1, t2 - 8, 'The same number, silenced at random', '1,409 NEURONS \u00b7 SCATTERED ACROSS THE WHOLE BRAIN'),
                          (t2, n, 'Nothing broke. Where the damage falls is what matters.', None)])
        self.note(ly, a)
        return self.finish(c, ly)

    def sc_close(self, f, n, F, draw):
        if f == 0:
            self.tr = self.zero.clone()
        self.tr = trace_update(self.tr, self.mark(self.cnt(self.fr_m[9][20 + f % 40])))
        if not draw:
            return None
        a = window(f, 0, n, 25)
        self.set_cam(F, yaw=0.45 - 0.9 * f / n, pitch=0.16)
        c = self.canvas()
        self.brain(c, self.L['full'], a=0.85 * a, trace=self.tr, hl=self.out_mask, dmg=torch.from_numpy(self.dmg_m[9]).to(self.dev),
                   zoom=self.Z * (0.90 + 0.14 * f / n), feather=80)
        ly = Layer((self.W, self.H))
        ft = font('italic', self.L['title'] + 8)
        y = self.L['title_y'] - 46
        ly.text((self.W / 2, y), 'The brain still knew.', ft, INK, window(f, self.ln('close', 0) - 4, n, 20), anchor='ma')
        ly.text((self.W / 2, y + self.L['title'] + 22), 'The body never heard it.', ft, INK, window(f, self.ln('close', 1) - 4, n, 20),
                anchor='ma')
        return self.finish(c, ly)

    def sc_open(self, f, n, F, draw):
        if not draw:
            return None
        a = window(f, 0, n, 20)
        im = Image.new('RGB', (self.W, self.H), (0, 0, 0))
        ly = Layer((self.W, self.H))
        shot, info = ROOT / 'work' / 'github' / 'repo.png', ROOT / 'work' / 'github' / 'repo.json'
        url = json.loads(info.read_text(encoding='utf-8'))['url'] if info.exists() else None
        if shot.exists():
            if not hasattr(self, 'shot'):
                self.shot = Image.open(shot).convert('RGB')
            bw = 1180 if self.land else 980
            bh = int(bw * self.shot.height / self.shot.width)
            bh = min(bh, 660 if self.land else 760)
            k = 1.0 + 0.04 * f / n                                 # slow push in
            sw, sh = self.shot.width / k, self.shot.width / k * bh / bw
            crop = self.shot.crop((int((self.shot.width - sw) / 2), 0, int((self.shot.width + sw) / 2), int(min(sh, self.shot.height))))
            card = crop.resize((bw, bh), Image.LANCZOS)
            if a < 1:
                card = Image.eval(card, lambda v: int(v * a))
            x0, y0 = (self.W - bw) // 2, 90 if self.land else 330
            im.paste(card, (x0, y0))
            ly.dr.rectangle((x0 - 1, y0 - 1, x0 + bw, y0 + bh), outline=(255, 255, 255, int(70 * a)), width=1)
        self.title(ly, 'Open to everyone', (url.replace('https://', '').upper() + ' \u00b7 METHOD \u00b7 CODE \u00b7 DATA') if url
                   else 'METHOD \u00b7 CODE \u00b7 DATA', a)
        return ly.onto(im)

    def sc_outro(self, f, n, F, draw):
        if f == 0:
            self.tr = self.zero.clone()
        self.tr = trace_update(self.tr, self.cnt(self.fr_m[9][20 + f % 40]))
        if not draw:
            return None
        a = window(f, 0, n, 25)
        self.set_cam(F, yaw=0.5 - 1.0 * f / n, pitch=0.16)
        c = self.canvas()
        self.brain(c, self.L['full'], a=0.30 * a, trace=self.tr, hl=self.out_mask,
                   dmg=torch.from_numpy(self.dmg_m[9]).to(self.dev), zoom=self.Z * (0.95 + 0.10 * f / n), feather=80)
        ly = Layer((self.W, self.H))
        wd = self.L['out_w']
        x0 = (self.W - wd) / 2
        y = 150 if self.land else 170
        a1, a2, a3 = window(f, 8, n), window(f, 60, n), window(f, 110, n)
        ly.spaced(x0, y, 'ABOUT THIS MODEL', font('semi', self.L['sub']), CORAL, a1, sp=self.L['sp'], align='l')
        y += 50
        fd = font('italic', 36 if self.land else 31)
        for ln in wrap(ly.dr, DISCLAIMER, fd, wd):
            ly.text((x0, y), ln, fd, INK, a1)
            y += 52 if self.land else 45
        y += 34
        ly.line((x0, y), (x0 + wd, y), INK, 0.25 * a2)
        y += 30
        ly.spaced(x0, y, 'BUILT ON', font('semi', self.L['sub'] - 3), DIM, a2, sp=3, align='l')
        y += 38
        fc = font('sans', 21 if self.land else 18)
        refs = ['Wiring map: FlyWire. Dorkenwald et al. 2024 and Schlegel et al. 2024, Nature.',
                'Brain model: Shiu et al. 2024, Nature.',
                'Body model: NeuroMechFly. Lobato-Rios et al. 2022 and Wang-Chen et al. 2024, Nature Methods.',
                'The link between brain and legs is a simple rule set for this project. It is not measured biology.',
                'Narration: computer-generated voice. Sound: made from the simulated spike counts.']
        for r in refs:
            for ln in wrap(ly.dr, r, fc, wd):
                ly.text((x0, y), ln, fc, DIM, a2)
                y += 32 if self.land else 27
        y += 40
        ly.text((x0, y), 'Abdul Raheem Nazir', font('italic', 34 if self.land else 28), INK, a3)
        ly.spaced(x0, y + (50 if self.land else 42), 'DECEMBER 2026', font('semi', self.L['sub'] - 3), DIM, a3, sp=3, align='l')
        return self.finish(c, ly)

    def thumbnail(self, out):
        """A still for the video's cover: the half-silenced brain, still firing, above the fly that has stopped."""
        import imageio_ffmpeg
        self.tr = self.zero.clone()
        d = torch.from_numpy(self.dmg_m[5]).to(self.dev)
        for i in range(60):
            self.tr = trace_update(self.tr, self.cnt(self.fr_m[5][i]))
        self.set_cam(0, yaw=-0.42, pitch=0.2)
        c = self.canvas()
        if self.land:
            box, z = (600, -150, 1800, 1080), 0.93
            fw, fx, fy = 640, 1180, 716
        else:
            box, z = (0, 150, self.W, 720), 1.06
            fw, fx, fy = 520, 280, 800
        # drawn on a larger sheet so the brain can run off the edge of the cover
        pad = 500
        big = torch.zeros((self.H + 2 * pad, self.W + 2 * pad, 3), device=self.dev)
        self.brain(big, (box[0] + pad, box[1] + pad, box[2], box[3]), trace=self.tr, hl=self.out_mask, dmg=d, zoom=z,
                   hl_gain=3.6, dmg_gain=2.0, exposure=1.45)
        c = big[pad:pad + self.H, pad:pad + self.W]
        im = self.to_pil(c)
        # the fly driven by the damaged brain, at the moment it has stopped
        clip = ROOT / 'work' / 'body' / 'walk_damaged.mp4'
        if clip.exists():
            gen = imageio_ffmpeg.read_frames(str(clip))
            size = next(gen)['size']
            raw = None
            for raw in gen:
                pass
            fly = Image.frombytes('RGB', size, raw)
            fh = int(fw * size[1] / size[0])
            fly = fly.resize((fw, fh), Image.LANCZOS)
            yy, xx = np.mgrid[0:fh, 0:fw]
            r = np.sqrt(((xx - fw / 2) / (fw / 2)) ** 2 + ((yy - fh * 0.52) / (fh / 2)) ** 2)
            m = np.clip((1.0 - r) / 0.45, 0, 1) ** 1.3 * 0.82
            im.paste(fly, (fx, fy), Image.fromarray((m * 255).astype(np.uint8), 'L'))
        ly = Layer((self.W, self.H))
        # the cut between them: a line that leaves the brain and does not arrive
        cx = fx + fw // 2
        y0, y1 = fy - (70 if self.land else 56), fy + (40 if self.land else 30)
        for k, yv in enumerate(range(y0, y1, 9)):
            al = int(230 * max(0.0, 1 - k / ((y1 - y0) / 9 * 0.62)))
            if al > 0:
                ly.dr.line((cx, yv, cx, yv + 4), fill=CORAL + (al,), width=3)
        ly.spaced(cx + 22, y0 + 4, 'SIGNAL LOST', font('semi', 22 if self.land else 19), CORAL, 1.0, sp=5, align='l')
        if self.land:
            x, y = 90, 214
            for k, wd_ in enumerate(('MOTOR', 'NEURON', 'DISEASE')):
                ly.spaced(x, y + k * 136, wd_, font('serif', 132), INK, 1.0, sp=14, align='l')
            ly.text((x, y + 440), 'The brain still fires.', font('italic', 66), INK)
            ly.text((x, y + 520), 'The body never hears it.', font('italic', 66), CORAL)
            ly.spaced(x, y + 636, 'SIMULATED IN A FRUIT FLY\u2019S BRAIN', font('semi', 24), DIM, 1.0, sp=5, align='l')
        else:
            ly.spaced(self.W / 2 + 7, 60, 'MOTOR NEURON', font('serif', 96), INK, 1.0, sp=12)
            ly.spaced(self.W / 2 + 7, 172, 'DISEASE', font('serif', 96), INK, 1.0, sp=12)
            ly.text((self.W / 2, 1108), 'The brain still fires.', font('italic', 64), INK, anchor='ma')
            ly.text((self.W / 2, 1184), 'The body never hears it.', font('italic', 64), CORAL, anchor='ma')
            ly.spaced(self.W / 2, 1288, 'SIMULATED IN A FRUIT FLY\u2019S BRAIN', font('semi', 19), DIM, 1.0, sp=4)
        im = ly.onto(im)
        im.save(out)
        print('wrote', out)

    # ------------------------------------------------------------------ output
    def scene_frame(self, name, f, draw=True):
        s, n = self.starts[name]
        self.set_cam(s + f)
        return getattr(self, 'sc_' + name)(f, n, s + f, draw)

    def join(self, old, new, u, how):
        """One frame of a scene change: the old picture leaves as the new one arrives. Both fade on black, so they add."""
        if how == 'mix':
            return ImageChops.add(old, new)
        e = ease(u)
        d = (0.16 * self.W, 0.0) if how == 'left' else (0.0, 0.14 * self.H)
        out = Image.new('RGB', (self.W, self.H), (0, 0, 0))
        out.paste(old, (int(round(-e * d[0])), int(round(-e * d[1]))))
        nw = Image.new('RGB', (self.W, self.H), (0, 0, 0))
        nw.paste(new, (int(round((1 - e) * d[0])), int(round((1 - e) * d[1]))))
        return ImageChops.add(out, nw)

    def frames(self, draw=True):
        """Every film frame in order. The last XFADE frames of a scene are held back and joined to the start of the next."""
        self.envs = []
        held = []
        for si, (name, n) in enumerate(SCENES):
            keep = []
            for f in range(n):
                self.env = (0.0, 0.0)
                im = self.scene_frame(name, f, draw)
                env = self.env
                if f < len(held):
                    old, oenv = held[f]
                    if draw:
                        im = self.join(old, im, (f + 0.5) / XFADE, ENTER.get(name, 'mix'))
                    env = (env[0] + oenv[0], env[1] + oenv[1])
                if si < len(SCENES) - 1 and f >= n - XFADE:
                    keep.append((im, env))
                    continue
                self.envs.append(env)
                yield im
            held = keep

    def write_env(self):
        """Spike counts per film frame, without drawing anything (fast). Used by make_sound.py."""
        self.env_only = True
        for _ in self.frames(draw=False):
            pass
        out = ROOT / 'work' / 'film_env.npz'
        np.savez(out, env=np.array(self.envs, dtype=np.float64), scenes=np.array([n for n, _ in SCENES]),
                 lengths=np.array([k for _, k in SCENES]), fps=FPS)
        print('wrote', out, len(self.envs), 'frames')

    def write(self, out):
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [ff, '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{self.W}x{self.H}', '-r', str(FPS), '-i', '-',
               '-c:v', 'libx264', '-preset', 'slow', '-crf', '19', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out)]
        pr = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        for k, im in enumerate(self.frames()):
            pr.stdin.write(im.tobytes())
            if k % 90 == 0:
                print(f'frame {k}/{self.total}', flush=True)
        pr.stdin.close()
        pr.wait()
        print('wrote', out, f'{self.total / FPS:.1f} s')


def wrap(dr, text, fnt, width):
    words, lines, cur = text.split(), [], ''
    for wd in words:
        t = (cur + ' ' + wd).strip()
        if dr.textlength(t, font=fnt) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = wd
    lines.append(cur)
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layout', default='landscape')
    ap.add_argument('--preview', nargs='*', help='scene:frame pairs, for example damage:300')
    ap.add_argument('--env', action='store_true', help='only write the per-frame spike counts for the sound')
    ap.add_argument('--thumb', action='store_true', help='only write the cover image')
    args = ap.parse_args()
    v = Film(args.layout)
    if args.thumb:
        v.thumbnail(ROOT / 'results' / 'video' / f'{v.L["name"].replace("film", "thumbnail")}.png')
        return
    if args.env:
        v.write_env()
        return
    if args.preview is not None:
        pv = ROOT / 'work' / 'preview'
        pv.mkdir(parents=True, exist_ok=True)
        want = {}
        for s in args.preview:
            nme, fr = s.split(':')
            want.setdefault(nme, set()).add(int(fr))
        for nme, frs in want.items():
            for f in range(max(frs) + 1):
                im = v.scene_frame(nme, f, draw=f in frs)
                if f in frs:
                    im.save(pv / f'film_{args.layout}_{nme}_{f:03d}.png')
        print('previews written')
        return
    v.write(ROOT / 'results' / 'video' / f'{v.L["name"]}_silent.mp4')


if __name__ == '__main__':
    main()
