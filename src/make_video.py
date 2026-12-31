"""Step 5/6: render the comparison video.

Five copies of the same fly brain: one healthy (centre) and four with a damage pattern
that grows from 10% to 100%. Every flash is a real simulated spike from work/video/*.npz.
The numbers under each panel come from the sweep (results/data/*.csv).

Usage:
  python make_video.py                    full video  -> results/video/fly_brain_damage_16x9.mp4
  python make_video.py --layout portrait  4:5 version -> results/video/fly_brain_damage_4x5.mp4
  python make_video.py --preview 200 500  write those frame numbers as PNGs to work/preview/
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from brainviz import BrainRenderer, trace_update  # noqa: E402

FPS = 30
PATS = ['dopamine', 'gaba', 'synapse', 'motor']
NAME = {'healthy': 'Healthy brain', 'dopamine': "Parkinson's-type damage", 'gaba': 'Epilepsy-type damage',
        'synapse': "Alzheimer's-type damage", 'motor': 'MND-type damage'}
WHAT = {'healthy': 'nothing removed', 'dopamine': 'dopamine neurons silenced', 'gaba': 'inhibitory neurons silenced',
        'synapse': 'synapses weakened, spreading from the memory centre',
        'motor': 'motor and descending neurons silenced'}
ACCENT = {'healthy': (239, 239, 239), 'dopamine': (51, 140, 237), 'gaba': (231, 102, 36),
          'synapse': (0, 168, 136), 'motor': (210, 142, 5)}
INK, INK2, INK3 = (239, 239, 239), (156, 156, 156), (104, 108, 118)
BG = (4, 6, 11)
RENDER = dict(act_gain=0.26, t_white=5.0, t_hot=11.0, exposure=1.2, base_gain=0.45, dmg_gain=0.6)
DISCLAIMER = ('This is a computational model using insect neural wiring. It demonstrates how different damage '
              'patterns affect network function. It is not a clinical tool and does not make claims about '
              'human disease progression.')
FONT_DIR = Path('C:/Windows/Fonts')


def font(size, weight='regular'):
    f = {'regular': 'segoeui.ttf', 'semibold': 'seguisb.ttf', 'bold': 'segoeuib.ttf', 'light': 'segoeuil.ttf'}[weight]
    return ImageFont.truetype(str(FONT_DIR / f), size)


LAYOUTS = {
    'landscape': dict(
        W=1920, H=1080, name='fly_brain_damage_16x9',
        panels={'dopamine': (30, 150, 610, 322), 'gaba': (1280, 150, 610, 322),
                'synapse': (30, 610, 610, 322), 'motor': (1280, 610, 610, 322),
                'healthy': (580, 335, 760, 400)},
        label_dy=6, title_xy=(60, 34), title_size=44, meter=(960, 150), meter_size=112,
        hero=(210, 170, 1500, 790), legend_xy=(960, 905), disclaimer_y=1047, disclaimer_size=15,
        label_sizes=(25, 17, 16), wrap_what=60),
    'portrait': dict(
        W=1080, H=1350, name='fly_brain_damage_4x5',
        panels={'healthy': (100, 138, 880, 400),
                'dopamine': (20, 690, 520, 212), 'gaba': (540, 690, 520, 212),
                'synapse': (20, 985, 520, 212), 'motor': (540, 985, 520, 212)},
        label_dy=-2, title_xy=(40, 28), title_size=40, meter=(965, 112), meter_size=58,
        hero=(40, 330, 1000, 560), legend_xy=(540, 648), disclaimer_y=1326, disclaimer_size=12,
        label_sizes=(22, 15, 15), wrap_what=44),
}


def load_stats():
    """activity ratio (all-senses stimulus) and read-out accuracy per pattern and level, from the sweep."""
    d = ROOT / 'results' / 'data'
    stats = {}
    try:
        net = pd.read_csv(d / 'network_activity.csv')
        acc = pd.read_csv(d / 'decoding_accuracy.csv')
        net = net[net.stim == 'all_senses']
        acc = acc[acc.stimulus == 'ALL']
        for p in PATS:
            for lv in np.round(np.arange(0.1, 1.01, 0.1), 1):
                a = net[(net.pattern == p) & np.isclose(net.level, lv)].activity_ratio
                c = acc[(acc.pattern == p) & np.isclose(acc.damage_level, lv)].accuracy
                if len(a) and len(c):
                    stats[(p, lv)] = (float(a.iloc[0]), float(c.iloc[0]))
        h = acc[acc.pattern == 'healthy'].accuracy
        stats['healthy_acc'] = float(h.iloc[0]) if len(h) else None
    except FileNotFoundError:
        pass
    return stats


class Video:
    def __init__(self, layout):
        self.L = LAYOUTS[layout]
        self.W, self.H = self.L['W'], self.L['H']
        self.R = BrainRenderer()
        self.dev = self.R.device
        self.data = {}
        for p in ['healthy'] + PATS:
            z = np.load(ROOT / 'work' / 'video' / f'{p}.npz')
            dmg = (~z['alive']).astype(np.float32) + (1.0 - z['health'])
            self.data[p] = dict(frames=z['frames'], dmg=np.clip(dmg, 0, 1))
        self.N = self.data['healthy']['frames'].shape[2]
        self.stats = load_stats()
        tf = ROOT / 'results' / 'data' / 'video_text.json'
        self.findings = json.loads(tf.read_text(encoding='utf-8')) if tf.exists() else None
        # timeline (frames)
        self.t_title, self.t_hero, self.t_x, self.t_level, self.t_outro = 96, 96, 24, 60, 300
        self.n_levels = 10
        self.total = self.t_title + self.t_hero + self.t_x + self.n_levels * self.t_level + self.t_outro
        self.traces = {p: torch.zeros(self.N, device=self.dev) for p in ['healthy'] + PATS}
        self.hero_trace = torch.zeros(self.N, device=self.dev)

    # ---------------------------------------------------------------- brains
    def yaw(self, f):
        return 0.30 * np.sin(2 * np.pi * f / (FPS * 15.0))

    def paste(self, canvas, img, x, y):
        h, w = img.shape[:2]
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w, self.W), min(y + h, self.H)
        canvas[y0:y1, x0:x1] = torch.maximum(canvas[y0:y1, x0:x1], img[y0 - y:y1 - y, x0 - x:x1 - x])

    def frame_counts(self, p, li, sf):
        fr = self.data[p]['frames'][li]
        return torch.from_numpy(fr[min(sf, fr.shape[0] - 1)].astype(np.float32)).to(self.dev)

    def grid(self, f_rel, fade=1.0, f_abs=0):
        """Grid scene. f_rel = frame index inside the damage sequence (can exceed it: hold on last level)."""
        li = min(f_rel // self.t_level, self.n_levels - 1)
        sf = f_rel - li * self.t_level if f_rel < self.n_levels * self.t_level else None
        canvas = torch.zeros((self.H, self.W, 3), device=self.dev)
        for p in ['healthy'] + PATS:
            x, y, w, h = self.L['panels'][p]
            pl = 0 if p == 'healthy' else li
            if sf is not None:
                if sf == 0:
                    self.traces[p] *= 0.25                       # new trial: activity resets
                self.traces[p] = trace_update(self.traces[p], self.frame_counts(p, pl, sf))
            else:                                                # hold: keep the final state alive
                self.traces[p] = trace_update(self.traces[p], self.frame_counts(p, pl, 40 + (f_rel % 20)))
            dmg = None
            if p != 'healthy':
                d_now = torch.from_numpy(self.data[p]['dmg'][li]).to(self.dev)
                d_prev = torch.from_numpy(self.data[p]['dmg'][li - 1]).to(self.dev) if li > 0 else torch.zeros_like(d_now)
                flash = float(np.exp(-(sf if sf is not None else 99) / 9.0))
                dmg = d_now + 2.5 * flash * (d_now - d_prev).clamp(min=0)
            img = self.R.render(w, h, trace=self.traces[p], dmg=dmg, yaw=self.yaw(f_abs), **RENDER)
            self.paste(canvas, img * fade, x, y)
        return canvas, li

    def hero(self, f, with_activity, fade=1.0):
        x, y, w, h = self.L['hero']
        tr = None
        if with_activity is not None:
            self.hero_trace = trace_update(self.hero_trace, self.frame_counts('healthy', 0, with_activity))
            tr = self.hero_trace
        img = self.R.render(w, h, trace=tr, yaw=self.yaw(f), **{**RENDER, 'base_gain': 0.8 if tr is None else 0.45})
        canvas = torch.zeros((self.H, self.W, 3), device=self.dev)
        self.paste(canvas, img * fade, x, y)
        return canvas

    # ---------------------------------------------------------------- text
    def to_pil(self, canvas):
        arr = (canvas.clamp(0, 1) * 255).byte().cpu().numpy()
        arr = np.maximum(arr, np.array(BG, dtype=np.uint8))
        return Image.fromarray(arr, 'RGB')

    @staticmethod
    def wrap(draw, text, fnt, width):
        words, lines, cur = text.split(), [], ''
        for wd in words:
            t = (cur + ' ' + wd).strip()
            if draw.textlength(t, font=fnt) <= width:
                cur = t
            else:
                lines.append(cur)
                cur = wd
        lines.append(cur)
        return lines

    def col(self, c, a):
        return tuple(int(BG[i] + (c[i] - BG[i]) * a) for i in range(3))

    def header(self, dr, a=1.0):
        x, y = self.L['title_xy']
        dr.text((x, y), 'What breaks first when a brain gets damaged?', font=font(self.L['title_size'], 'semibold'),
                fill=self.col(INK, a))
        dr.text((x, y + self.L['title_size'] + 14),
                'A real fruit fly brain: 138,639 neurons, 15 million connections. Every flash is a simulated spike.',
                font=font(int(self.L['title_size'] * 0.45), 'regular'), fill=self.col(INK2, a))

    def footer(self, dr, a=1.0):
        fs = self.L['disclaimer_size']
        fnt = font(fs)
        lines = self.wrap(dr, DISCLAIMER, fnt, self.W - 120)
        y = self.L['disclaimer_y'] - (len(lines) - 1) * (fs + 4)
        for i, ln in enumerate(lines):
            dr.text((self.W / 2, y + i * (fs + 4)), ln, font=fnt, fill=self.col(INK3, a), anchor='ma')

    def legend(self, dr, a=1.0):
        cx, y = self.L['legend_xy']
        items = [((36, 74, 160), 'quiet'), ((90, 190, 255), 'firing'), ((255, 255, 255), 'firing fast'),
                 ((255, 150, 40), 'far above healthy'), ((235, 40, 55), 'damaged')]
        fnt = font(17)
        widths = [16 + 8 + dr.textlength(t, font=fnt) + 26 for _, t in items]
        x = cx - sum(widths) / 2
        for (c, t), wd in zip(items, widths):
            dr.ellipse((x, y + 4, x + 14, y + 18), fill=self.col(c, a))
            dr.text((x + 22, y), t, font=fnt, fill=self.col(INK2, a))
            x += wd

    def meter(self, dr, level, a=1.0):
        cx, y = self.L['meter']
        s = self.L['meter_size']
        if self.W > self.H:
            dr.text((cx, y), 'DAMAGE LEVEL', font=font(19, 'semibold'), fill=self.col(INK2, a), anchor='ma')
            dr.text((cx, y + 22), f'{int(round(level * 100))}%', font=font(s, 'semibold'), fill=self.col(INK, a), anchor='ma')
            bw, by = 420, y + 22 + s + 26
        else:
            dr.text((cx, y - 4), 'DAMAGE', font=font(15, 'semibold'), fill=self.col(INK2, a), anchor='ma')
            dr.text((cx, y + 12), f'{int(round(level * 100))}%', font=font(s, 'semibold'), fill=self.col(INK, a), anchor='ma')
            return
        dr.rounded_rectangle((cx - bw / 2, by, cx + bw / 2, by + 6), 3, fill=self.col((48, 52, 62), a))
        dr.rounded_rectangle((cx - bw / 2, by, cx - bw / 2 + bw * level, by + 6), 3, fill=self.col(INK, a))

    def panel_labels(self, dr, li, a=1.0, show_stats=True):
        s1, s2, s3 = self.L['label_sizes']
        lv = round((li + 1) / 10, 1)
        for p in ['healthy'] + PATS:
            x, y, w, h = self.L['panels'][p]
            cx, ty = x + w / 2, y + h + self.L['label_dy']
            title = NAME[p] if p == 'healthy' else f'{NAME[p]} \u00b7 {int(lv * 100)}%'
            f1 = font(s1, 'semibold')
            tw = dr.textlength(title, font=f1)
            dr.rounded_rectangle((cx - tw / 2 - 20, ty + s1 * 0.42, cx - tw / 2 - 8, ty + s1 * 0.42 + 12), 3,
                                 fill=self.col(ACCENT[p], a))
            dr.text((cx + 6, ty), title, font=f1, fill=self.col(INK, a), anchor='ma')
            what = 'same input, nothing removed' if p == 'healthy' else WHAT[p]
            dr.text((cx, ty + s1 + 8), what, font=font(s2), fill=self.col(INK2, a), anchor='ma')
            if not show_stats:
                continue
            yy = ty + s1 + s2 + 20
            if p == 'healthy':
                ha = self.stats.get('healthy_acc')
                if ha is not None:
                    dr.text((cx, yy), f'activity 100%   \u00b7   read-out accuracy {ha * 100:.0f}%', font=font(s3, 'semibold'),
                            fill=self.col(INK, a), anchor='ma')
            elif (p, lv) in self.stats:
                act, acc = self.stats[(p, lv)]
                dr.text((cx, yy), f'activity {act * 100:.0f}% of healthy   \u00b7   read-out accuracy {acc * 100:.0f}%',
                        font=font(s3, 'semibold'), fill=self.col(INK, a), anchor='ma')

    # ---------------------------------------------------------------- frames
    def frame(self, f):
        a0, a1, a2 = self.t_title, self.t_title + self.t_hero, self.t_title + self.t_hero + self.t_x
        a3 = a2 + self.n_levels * self.t_level
        ease = lambda u: float(np.clip(u, 0, 1)) ** 2 * (3 - 2 * float(np.clip(u, 0, 1)))
        if f < a1:                                             # title, then healthy hero
            act = None if f < a0 else f - a0
            fade = ease(f / 20)
            im = self.to_pil(self.hero(f, act, fade))
            dr = ImageDraw.Draw(im)
            self.header(dr, ease(f / 25))
            cap = ('This is its wiring, mapped neuron by neuron.' if f < a0 else
                   'Healthy: taste, smell, touch and light arrive, and activity spreads through the brain.')
            ca = ease((f - (0 if f < a0 else a0)) / 15) * (1 - ease((f - (a0 - 12 if f < a0 else a1 - 12)) / 12))
            x, y, w, h = self.L['hero']
            fn = font(30 if self.W > self.H else 24, 'regular')
            for i, ln in enumerate(self.wrap(dr, cap, fn, self.W - 160)):
                dr.text((self.W / 2, y + h + 18 + i * 40), ln, font=fn, fill=self.col(INK, ca), anchor='ma')
            self.footer(dr, ease(f / 25))
            return im
        if f < a2:                                             # crossfade into the grid
            u = ease((f - a1) / self.t_x)
            self.hero_trace = self.hero_trace * 0.9
            c1 = self.hero(f, None, 1 - u)
            c2, _ = self.grid(0 * 0 + 0, fade=0.0, f_abs=f) if False else (torch.zeros_like(c1), 0)
            im = self.to_pil(c1 + c2)
            dr = ImageDraw.Draw(im)
            self.header(dr)
            fn = font(30 if self.W > self.H else 24, 'regular')
            x, y, w, h = self.L['hero']
            for i, ln in enumerate(self.wrap(dr, 'Now the same brain with four kinds of damage. Same input every time.',
                                             fn, self.W - 160)):
                dr.text((self.W / 2, y + h + 18 + i * 40), ln, font=fn, fill=self.col(INK, ease((f - a1) / 8)), anchor='ma')
            self.footer(dr)
            return im
        f_rel = f - a2
        if f < a3:
            sf = f_rel % self.t_level
            fade = min(1.0, 0.25 + sf / 6) if f_rel >= self.t_level else ease(sf / 12)
            canvas, li = self.grid(f_rel, fade=1.0, f_abs=f)
            im = self.to_pil(canvas * (fade if f_rel < self.t_level else 1.0))
            dr = ImageDraw.Draw(im)
            self.header(dr)
            self.meter(dr, (li + 1) / 10)
            self.panel_labels(dr, li)
            self.legend(dr)
            self.footer(dr)
            return im
        # outro: hold the 100% state, dimmed, with the findings on top
        u = ease((f - a3) / 20)
        canvas, li = self.grid(f_rel, fade=1.0, f_abs=f)
        im = self.to_pil(canvas * (1 - 0.78 * u))
        dr = ImageDraw.Draw(im)
        self.header(dr)
        if u < 1:
            self.panel_labels(dr, li, a=1 - u)
        self.outro(dr, u)
        self.footer(dr)
        return im

    def outro(self, dr, a):
        big = self.W > self.H
        y = 250 if big else 300
        dr.text((self.W / 2, y), 'What broke first', font=font(54 if big else 44, 'semibold'), fill=self.col(INK, a), anchor='ma')
        y += 96 if big else 84
        if not self.findings:
            return
        f1, f2 = font(27 if big else 22, 'semibold'), font(23 if big else 19)
        width = 1240 if big else 940
        x0 = self.W / 2 - width / 2
        for item in self.findings['lines']:
            c = ACCENT[item['pattern']]
            dr.rounded_rectangle((x0, y + 9, x0 + 14, y + 23), 3, fill=self.col(c, a))
            dr.text((x0 + 30, y), item['title'], font=f1, fill=self.col(INK, a))
            y += 40 if big else 34
            for ln in self.wrap(dr, item['text'], f2, width - 30):
                dr.text((x0 + 30, y), ln, font=f2, fill=self.col(INK2, a))
                y += 32 if big else 27
            y += 22 if big else 16

    # ---------------------------------------------------------------- output
    def write(self, out):
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = [ff, '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{self.W}x{self.H}', '-r', str(FPS), '-i', '-',
               '-c:v', 'libx264', '-preset', 'slow', '-crf', '17', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out)]
        pr = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
        for f in range(self.total):
            pr.stdin.write(self.frame(f).tobytes())
            if f % 60 == 0:
                print(f'frame {f}/{self.total}', flush=True)
        pr.stdin.close()
        pr.wait()
        print('wrote', out, f'{self.total / FPS:.1f} s')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--layout', default='landscape')
    ap.add_argument('--preview', type=int, nargs='*')
    args = ap.parse_args()
    v = Video(args.layout)
    if args.preview is not None:
        want = set(args.preview)
        (ROOT / 'work' / 'preview').mkdir(parents=True, exist_ok=True)
        for f in range(max(want) + 1):
            im = v.frame(f)
            if f in want:
                im.save(ROOT / 'work' / 'preview' / f'{args.layout}_{f:04d}.png')
        print('previews written')
        return
    v.write(ROOT / 'results' / 'video' / f'{v.L["name"]}.mp4')


if __name__ == '__main__':
    main()
