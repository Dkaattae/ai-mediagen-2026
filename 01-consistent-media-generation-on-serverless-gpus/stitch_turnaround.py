"""Stitch every clipA-sN with every clipB-sM from flf_turnaround.py into one-way turnarounds.

B's first frame is A's last (the shared back key frame), so it is dropped. Also tiles a frame
sheet per turnaround. Runs locally, no GPU:

    uv run --no-project --with imageio --with av --with pillow --with numpy \
        python stitch_turnaround.py runs/tryon-photo/ponytail/flf
"""
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from PIL import Image, ImageDraw

d = Path(sys.argv[1])


def frames(p):
    return list(iio.imread(p, plugin="pyav"))


def sheet(fr, path, n=12):
    idx = np.linspace(0, len(fr) - 1, n).round().astype(int)
    w, h = 160, round(160 * fr[0].shape[0] / fr[0].shape[1])
    S = Image.new("RGB", (w * n, h + 18), "white")
    dr = ImageDraw.Draw(S)
    for k, i in enumerate(idx):
        S.paste(Image.fromarray(fr[i]).resize((w, h)), (k * w, 18))
        dr.text((k * w + 4, 3), f"f{i}", fill="black")
    S.save(path)


A = {p.stem.split("-s")[1]: frames(p) for p in sorted(d.glob("clipA-s*.mp4"))}
B = {p.stem.split("-s")[1]: frames(p) for p in sorted(d.glob("clipB-s*.mp4"))}
for sa, fa in A.items():
    for sb, fb in B.items():
        full = fa + fb[1:]
        name = f"turnaround-A{sa}-B{sb}"
        iio.imwrite(d / f"{name}.mp4", np.stack(full), fps=16, codec="libx264", plugin="pyav")
        sheet(full, d / f"{name}-frames.png", n=16)
        print(name, len(full), "frames")
