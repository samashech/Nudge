#!/usr/bin/env python3
"""Draws Nub, nudge's character, in each mood. Run once: python3 make_character.py"""
import subprocess
from pathlib import Path

OUT = Path(__file__).parent / "assets"
BODY, DARK, BELLY, CHEEK = "#ffb84d", "#3b2a1a", "#ffe2a8", "#ff8f6b"


def eye(x, y, look=(0, 0), closed=False, wide=False):
    if closed:
        return f'<path d="M{x-9} {y} q9 -9 18 0" fill="none" stroke="{DARK}" stroke-width="4" stroke-linecap="round"/>'
    r = 12 if wide else 10
    return (f'<circle cx="{x}" cy="{y}" r="{r}" fill="#fff" stroke="{DARK}" stroke-width="3"/>'
            f'<circle cx="{x+look[0]}" cy="{y+look[1]}" r="4.5" fill="{DARK}"/>')


def nub(eyes, mouth, arm, extra=""):
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="256" height="256">
  <path d="M64 30 q-4 -14 6 -18" fill="none" stroke="{DARK}" stroke-width="4" stroke-linecap="round"/>
  <circle cx="71" cy="11" r="6" fill="{CHEEK}" stroke="{DARK}" stroke-width="3"/>
  {arm}
  <path d="M22 78 C22 44 42 28 64 28 C86 28 106 44 106 78 C106 104 90 116 64 116 C38 116 22 104 22 78 Z"
        fill="{BODY}" stroke="{DARK}" stroke-width="4" stroke-linejoin="round"/>
  <ellipse cx="64" cy="92" rx="24" ry="17" fill="{BELLY}"/>
  <circle cx="36" cy="80" r="6" fill="{CHEEK}" opacity=".7"/><circle cx="92" cy="80" r="6" fill="{CHEEK}" opacity=".7"/>
  {eyes}
  {mouth}
  {extra}
</svg>'''


def arm(d):
    return (f'<path d="{d}" fill="none" stroke="{DARK}" stroke-width="13" stroke-linecap="round"/>'
            f'<path d="{d}" fill="none" stroke="{BODY}" stroke-width="7" stroke-linecap="round"/>')


smile = f'<path d="M54 80 q10 9 20 0" fill="none" stroke="{DARK}" stroke-width="4" stroke-linecap="round"/>'
grin = f'<path d="M52 78 q12 16 24 0 z" fill="{DARK}"/>'
hmm = f'<path d="M56 83 q6 -4 14 1" fill="none" stroke="{DARK}" stroke-width="4" stroke-linecap="round"/>'
oh = f'<ellipse cx="64" cy="84" rx="5" ry="6" fill="{DARK}"/>'
text = lambda ch, x, y, s: (f'<text x="{x}" y="{y}" font-family="sans-serif" font-weight="900" font-size="{s}" '
                            f'fill="{CHEEK}" stroke="{DARK}" stroke-width="2.5" paint-order="stroke">{ch}</text>')

MOODS = {
    # telling you something: pointing arm, looking at you
    "fact": nub(eye(48, 62) + eye(80, 62), smile, arm("M102 84 q16 -2 20 -16")),
    # asking: eyes up, head-scratch, question mark
    "question": nub(eye(48, 62, (2, -4), wide=True) + eye(80, 62, (2, -4), wide=True), hmm,
                    arm("M24 84 q-14 -8 -6 -30"), text("?", 96, 30, 34)),
    # answer you knew: happy closed eyes, both arms up
    "cheer": nub(eye(48, 64, closed=True) + eye(80, 64, closed=True), grin,
                 arm("M24 76 q-14 -14 -8 -32") + arm("M104 76 q14 -14 8 -32"), text("!", 104, 26, 30)),
    # asking you back to a video: waving, looking sideways
    "wave": nub(eye(48, 62, (3, 1)) + eye(80, 62, (3, 1)), oh,
                arm("M104 78 q18 -10 12 -36"),
                f'<path d="M100 30 q5 -6 12 -4 M104 20 q7 -6 15 -2" fill="none" stroke="{DARK}" stroke-width="3" stroke-linecap="round"/>'),
}

OUT.mkdir(exist_ok=True)
for name, svg in MOODS.items():
    (OUT / f"{name}.svg").write_text(svg)
    subprocess.run(["rsvg-convert", "-w", "256", str(OUT / f"{name}.svg"), "-o", str(OUT / f"{name}.png")], check=True)
print("wrote", ", ".join(MOODS))
