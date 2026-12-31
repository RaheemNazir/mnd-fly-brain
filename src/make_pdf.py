"""Turn results/summary.md into results/summary.pdf (markdown -> HTML -> PDF with headless Edge)."""
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[1]
EDGE = [r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe',
        r'C:\Program Files\Google\Chrome\Application\chrome.exe']

CSS = """
@page { size: A4; margin: 17mm 16mm 17mm 16mm; }
body { font-family: 'Segoe UI', Arial, sans-serif; font-size: 10.5pt; line-height: 1.5; color: #1b1b1b; }
h1 { font-size: 21pt; margin: 0 0 4pt 0; line-height: 1.2; }
h2 { font-size: 14pt; margin: 20pt 0 6pt 0; padding-bottom: 3pt; border-bottom: 1px solid #d5d5d5; break-after: avoid; }
h3 { font-size: 11.5pt; margin: 14pt 0 4pt 0; break-after: avoid; }
p, li { margin: 0 0 6pt 0; }
table { border-collapse: collapse; margin: 6pt 0 12pt 0; font-size: 9.3pt; width: 100%; break-inside: avoid; }
th, td { border-bottom: 1px solid #dddddd; padding: 3.5pt 6pt; text-align: left; vertical-align: top; }
th { border-bottom: 1.5px solid #888888; font-weight: 600; }
img { max-width: 100%; margin: 6pt 0 10pt 0; break-inside: avoid; border-radius: 4px; }
blockquote { margin: 8pt 0; padding: 8pt 12pt; background: #f3f3f3; border-left: 3px solid #666666; }
blockquote p { margin: 0; }
code { font-family: Consolas, monospace; font-size: 9.3pt; background: #f1f1f1; padding: 0 3px; border-radius: 3px; }
"""


def main(name='summary'):
    md = (ROOT / 'results' / f'{name}.md').read_text(encoding='utf-8')
    body = markdown.markdown(md, extensions=['tables', 'sane_lists'])
    html = f'<!doctype html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body>{body}</body></html>'
    hp = ROOT / 'results' / f'_{name}.html'
    hp.write_text(html, encoding='utf-8')
    exe = next(e for e in EDGE if Path(e).exists())
    out = ROOT / 'results' / f'{name}.pdf'
    subprocess.run([exe, '--headless', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={out}',
                    hp.as_uri()], check=True, capture_output=True, timeout=180)
    hp.unlink()
    print('wrote', out)


if __name__ == '__main__':
    main(*sys.argv[1:])
