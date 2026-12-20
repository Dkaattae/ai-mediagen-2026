"""Remove Wan's held frames (stutter) and motion-interpolate the gaps, keeping length and fps.

A frame within 2.5 (mean abs pixel difference) of the last kept one counts as held. Runs locally:

    uv run --no-project --with imageio --with av --with numpy --with pillow --with imageio-ffmpeg \
        python smooth_video.py in.mp4 out-smooth.mp4
"""
import sys, subprocess, tempfile, numpy as np, imageio.v3 as iio, imageio_ffmpeg
from pathlib import Path
from PIL import Image
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
f = list(iio.imread(src, plugin="pyav"))
keep = [0]
for i in range(1, len(f)):
    if np.abs(f[i].astype(np.float32) - f[keep[-1]].astype(np.float32)).mean() >= 2.5 or i == len(f) - 1:
        keep.append(i)
print(f"kept {len(keep)} of {len(f)}; dropped {sorted(set(range(len(f))) - set(keep))}")
tmp = Path(tempfile.mkdtemp())
lines = []
for n, i in enumerate(keep):
    Image.fromarray(f[i]).save(tmp / f"{n:03d}.png")
    lines.append(f"file '{tmp}/{n:03d}.png'")
    if n + 1 < len(keep):
        lines.append(f"duration {(keep[n + 1] - i) / 16}")
lines.append(f"file '{tmp}/{len(keep) - 1:03d}.png'")
(tmp / "list.txt").write_text("\n".join(lines) + "\n")
subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
                "-i", str(tmp / "list.txt"), "-vf",
                "minterpolate=fps=16:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1",
                "-frames:v", str(len(f)), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(dst)], check=True)
