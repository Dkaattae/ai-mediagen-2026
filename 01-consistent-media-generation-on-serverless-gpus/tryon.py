"""Try-on looks for Homework 1: one human from a measurement prompt, in outfits and scenes, on a Sana Endpoint.

    look profile -> text (prompt) -> image (Sana Endpoint) -> card (Pillow, no GPU)

The human is controlled by its prompt and a fixed seed only: same human prompt, same seed, every look.
nb-tryon-looks.ipynb runs one look step by step, then the batch. nb-homework-01.ipynb reads the
batch's metrics_batch.json and turns the times into a cost per look.

metrics_batch.json has the same shape as the lesson 04 Job's, so costs.py reads it:
steps -> {name: {load_s, latency_s: {look_id: s}, median_s}}.
"""
from __future__ import annotations

import csv
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict, Field

from common import asset_record, write_json
from image import ImageGenerator
from models import SANA

LOOKS_CSV = Path(__file__).with_name("looks.csv")

SCENES = {
    "city": "walking down a busy city street on the way to work, morning light",
    "beach": "walking casually on a sunny beach by the sea",
    "studio": "standing in a photo studio, plain light grey backdrop, soft even light",
}

VIEWS = {
    "front": "full body shot from head to shoes, facing the camera",
    "side": "full body shot from head to shoes, side profile view, facing left",
    "back": "full body shot from head to shoes, seen from behind, facing away from the camera",
}

STYLE = "photorealistic fashion photo, sharp focus on the clothes, no text, no watermark"


class Human(BaseModel):
    """The model's body: a prompt built from measurements, and a fixed seed. Nothing else controls it."""

    model_config = ConfigDict(frozen=True)

    height_in: float = Field(gt=40, lt=96)
    waist_in: float = Field(gt=15, lt=70)
    chest_in: float = Field(gt=20, lt=70)
    hair: str = "long curly hair"
    # Sana barely reads the numbers above as proportions, so the build is also said in words.
    # Empty keeps the old prompt (and the old images) unchanged.
    build: str = ""
    seed: int = SANA.seed

    def prompt(self) -> str:
        build = f", {self.build}" if self.build else ""
        return (
            f"a fashion try-on model with {self.hair}{build}, body measurements: "
            f"height {self.height_in:g} inches, waist {self.waist_in:g} inches, "
            f"chest {self.chest_in:g} inches"
        )


class Look(BaseModel):
    """One row of looks.csv: what the human wears, where, and from which side."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    outfit: str = Field(min_length=1)  # top, bottom, accessory in one go: no layers in week 1
    scene: str
    view: str

    def model_post_init(self, _context) -> None:
        if self.scene not in SCENES:
            raise ValueError(f"{self.id}: unknown scene {self.scene!r}, pick one of {list(SCENES)}")
        if self.view not in VIEWS:
            raise ValueError(f"{self.id}: unknown view {self.view!r}, pick one of {list(VIEWS)}")


class LookText(BaseModel):
    """The recipe of one image: enough to read back what was asked for."""

    look_id: str
    model: str
    prompt: str
    seed: int
    size: str
    num_inference_steps: int
    guidance_scale: float
    outfit: str
    scene: str
    view: str


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


def load_looks(n: int | None = None, path: Path = LOOKS_CSV) -> list[Look]:
    """The first n looks of the CSV (all if n is None). A bad row fails here, before any GPU call."""
    with Path(path).open(newline="") as f:
        looks = [Look(**row) for row in csv.DictReader(f)]
    ids = [look.id for look in looks]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate look ids in {path}")
    return looks if n is None else looks[:n]


def write_text(human: Human, look: Look, generator: ImageGenerator) -> LookText:
    """Step 1 (CPU): the prompt. Human first, then the outfit, the view and the scene."""
    prompt = (
        f"{human.prompt()}, wearing {look.outfit}. {VIEWS[look.view]}, "
        f"{SCENES[look.scene]}. {STYLE}"
    )
    return LookText(
        look_id=look.id,
        model=generator.model,
        prompt=prompt,
        seed=human.seed,
        size=SANA.size,
        num_inference_steps=SANA.num_inference_steps,
        guidance_scale=SANA.guidance_scale,
        outfit=look.outfit,
        scene=look.scene,
        view=look.view,
    )


def draw_image(generator: ImageGenerator, text: LookText, out: Path) -> Path:
    """Step 2 (GPU, on the Endpoint): one Sana image from the recipe."""
    return generator.generate_image(
        text.prompt,
        out=out,
        seed=text.seed,
        size=text.size,
        num_inference_steps=text.num_inference_steps,
        guidance_scale=text.guidance_scale,
    )


def render_card(image_path: Path, text: LookText, human: Human) -> Image.Image:
    """Step 3 (CPU): the image with a caption: measurements, outfit, scene and view."""
    img = Image.open(image_path).convert("RGB")
    pad, width = 24, img.width + 48
    font = ImageFont.load_default(size=18)
    small = ImageFont.load_default(size=15)
    lines = [
        (f"{text.view} · {text.scene}", font),
        (f"height {human.height_in:g} in · waist {human.waist_in:g} in · chest {human.chest_in:g} in", small),
        *[(line, small) for line in _wrap(text.outfit, small, width - 2 * pad)],
    ]
    caption_h = sum(f.size + 8 for _, f in lines) + pad
    card = Image.new("RGB", (width, img.height + 2 * pad + caption_h), "white")
    card.paste(img, (pad, pad))
    draw = ImageDraw.Draw(card)
    y = img.height + 2 * pad
    for line, f in lines:
        draw.text((pad, y), line, fill="#1F2937", font=f)
        y += f.size + 8
    return card


def _wrap(text: str, font: ImageFont.FreeTypeFont, width: int) -> list[str]:
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    lines, current = [], ""
    for word in text.split():
        trial = f"{current} {word}".strip()
        if probe.textlength(trial, font=font) <= width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    return lines + [current] if current else lines


def _timed(fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    return result, time.perf_counter() - start


def run(
    generator: ImageGenerator,
    human: Human,
    *,
    n: int | None = 10,
    looks_csv: Path = LOOKS_CSV,
    out: Path,
    ready_wait_s: float | None,
    gpu: str,
    platform: str | None = None,
    region: str | None = None,
    billing: str | None = None,
) -> Path:
    """The batch: step by step, not look by look, like lesson 04's run(). Writes metrics_batch.json.

    ready_wait_s is the image step's load time: Endpoint RUNNING -> model served (wait_ready).
    The startup (Create -> RUNNING) isn't measurable from here; the cost notebook adds it.
    """
    looks = load_looks(n, looks_csv)
    out = Path(out)
    started_at = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    steps: dict[str, dict] = {
        "text": {"load_s": None, "latency_s": {}},
        "image": {"load_s": ready_wait_s, "latency_s": {}},
        "card": {"load_s": None, "latency_s": {}},
    }
    texts: dict[str, LookText] = {}

    log(f"text: {len(looks)} looks")
    for look in looks:
        folder = out / "looks" / look.id
        folder.mkdir(parents=True, exist_ok=True)
        text, s = _timed(write_text, human, look, generator)
        (folder / "look.json").write_text(text.model_dump_json(indent=2))
        texts[look.id] = text
        steps["text"]["latency_s"][look.id] = s

    log(f"image: {len(looks)} looks on {generator.model}")
    for i, look in enumerate(looks, 1):
        draw_image(generator, texts[look.id], out / "looks" / look.id / "image.png")
        steps["image"]["latency_s"][look.id] = generator.last_s  # request time, network included
        log(f"  image {i}/{len(looks)} {look.id}: {generator.last_s:.2f} s")

    log("card")
    for look in looks:
        folder = out / "looks" / look.id
        card, s = _timed(render_card, folder / "image.png", texts[look.id], human)
        card.save(folder / "card.png")
        steps["card"]["latency_s"][look.id] = s

    for step in steps.values():
        step["median_s"] = statistics.median(step["latency_s"].values())
    metrics = {
        "n": len(looks),
        "mode": "endpoint",
        "gpu": gpu,
        "platform": platform,
        "region": region,
        "billing": billing,
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "runtime_s": time.perf_counter() - t0,
        "human": human.model_dump(),
        "config": {"model": generator.model, **SANA.params, "seed": human.seed},
        "steps": steps,
        "assets": [asset_record(out / "looks" / look.id / "image.png") for look in looks],
    }
    write_json(out / "metrics_batch.json", metrics)
    log(f"done: {out / 'metrics_batch.json'}")
    return out
