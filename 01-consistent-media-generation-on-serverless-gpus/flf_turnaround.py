"""First-and-last-frame turnaround: two Wan2.2 clips between the front and back try-ons.

    clip A: front -> back  (she turns to her left, her right side passes the camera)
    clip B: back  -> front (she keeps turning to her left, her left side passes the camera)

Stitched A + B (sharing the back frame) is a one-way 360. Runs as a Nebius Job on the course
worker image; /data is the bucket. See PLAN-three-view-turnaround.md, option 1.

    python flf_turnaround.py --front /inputs/front.png --back /inputs/back.png --out /data/runs/flf/run1
"""

from __future__ import annotations

import inspect
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import typer

MODEL = "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
SIZE = (480, 832)  # width, height: portrait, the same as the single-image baseline
FRAMES = 41  # 4k + 1; A + B minus the shared back frame = 81 frames, about 5 s at 16 fps
FPS = 16
STEPS = 20
FLOW_SHIFT = 12.0  # the baseline Endpoint's settings, so the last frame is the only change
STYLE = (
    "The camera is static, the whole body stays in frame from head to shoes, plain light grey "
    "studio background, smooth natural motion, the clothes, bag and hair stay the same."
)
PROMPTS = {
    "A": "The woman slowly turns in place to her left, like on a turntable: from facing the camera, "
    "her right side turns toward the camera, then her back faces the camera. " + STYLE,
    "B": "The woman keeps slowly turning in place to her left, in the same direction, like on a "
    "turntable, never turning back: from her back facing the camera, her left side turns toward "
    "the camera, then she faces the camera. " + STYLE,
}
NEGATIVE = "turning back, reversing direction, walking away, camera movement, blurry, distorted body"


def log(message: str) -> None:
    print(time.strftime("%H:%M:%S"), message, flush=True)


def main(
    front: Path = typer.Option(...),
    back: Path = typer.Option(...),
    out: Path = typer.Option(...),
    seeds: str = "0,1",
) -> None:
    import diffusers

    log(f"diffusers {diffusers.__version__}")
    if "last_image" not in inspect.signature(diffusers.WanImageToVideoPipeline.__call__).parameters:
        log("this diffusers has no last_image; upgrading")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "diffusers"], check=True)
        log("upgraded; restarting")
        import os

        os.execv(sys.executable, [sys.executable, *sys.argv])

    import torch
    from diffusers import UniPCMultistepScheduler, WanImageToVideoPipeline
    from diffusers.utils import export_to_video
    from PIL import Image, ImageOps

    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pipe = WanImageToVideoPipeline.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=FLOW_SHIFT)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    load_s = time.time() - t0
    log(f"loaded {MODEL} in {load_s:.0f} s")

    def frame(path: Path) -> Image.Image:
        return ImageOps.fit(Image.open(path).convert("RGB"), SIZE, method=Image.Resampling.LANCZOS)

    keys = {"front": frame(front), "back": frame(back)}
    clips = {"A": ("front", "back"), "B": ("back", "front")}
    metrics = {"model": MODEL, "size": SIZE, "frames": FRAMES, "fps": FPS, "steps": STEPS,
               "flow_shift": FLOW_SHIFT, "load_s": load_s, "prompts": PROMPTS, "clips": {}}
    for seed in [int(s) for s in seeds.split(",")]:
        for name, (first, last) in clips.items():
            target = out / f"clip{name}-s{seed}.mp4"
            if target.exists():
                continue
            t = time.time()
            frames = pipe(
                image=keys[first],
                last_image=keys[last],
                prompt=PROMPTS[name],
                negative_prompt=NEGATIVE,
                width=SIZE[0],
                height=SIZE[1],
                num_frames=FRAMES,
                num_inference_steps=STEPS,
                guidance_scale=1.0,
                guidance_scale_2=1.0,
                generator=torch.Generator("cuda").manual_seed(seed),
            ).frames[0]
            # A bucket mount can't take an MP4 written in place: write locally, then copy.
            tmp = Path(tempfile.gettempdir()) / target.name
            export_to_video(frames, str(tmp), fps=FPS)
            shutil.copyfile(tmp, target)
            seconds = time.time() - t
            metrics["clips"][target.name] = {"first": first, "last": last, "seed": seed, "s": seconds}
            log(f"{target.name} in {seconds:.0f} s")
            local = Path(tempfile.gettempdir()) / "metrics.json"
            local.write_text(json.dumps(metrics, indent=2))
            shutil.copyfile(local, out / "metrics.json")
    log(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    typer.run(main)
