"""Try-on from a photo: a generated human wears the outfit in your photo, then turns around on video.

    human prompt                --Sana (Endpoint 1)-------------> human.png
    human.png + outfit photo    --Qwen-Image-Edit-2511 (Endpoint 2)--> tryon.png
    tryon.png                   --Wan2.2-I2V-A14B (Endpoint 3)--> turnaround.mp4

Each model runs on its own Endpoint. Steps hand over only through files in one run folder,
so you can run one Endpoint at a time: stop Sana before you create Qwen, stop Qwen before Wan.

The outfit is one photo with the top, the bottom and the accessory together: no layers yet.
Every step writes its recipe (<step>.json) next to its output, and metrics.json collects the
request times, so nb-homework-01-style cost math can read them later.
"""
from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path

import certifi
import requests
from PIL import Image, ImageOps
from pydantic import BaseModel

from common import write_json
from image import ImageGenerator
from models import QWEN_EDIT, SANA, WAN_I2V, ImageEditSpec, VideoSpec
from tryon import SCENES, STYLE, Human

# ================================================================ fixed sizes
# One aspect for every step, 9:16 portrait. Change them here only: the notebook and, later,
# the Job read them.
# - IMAGE_SIZE: the human (Sana) and the try-on (Qwen). Sana needs multiples of 32; 1024 is its
#   native long side. The try-on keeps the human's size, so the edit never reframes the person.
# - VIDEO_SIZE: Wan2.2 at 480p, the template's tested size turned portrait (832x480 -> 480x832).
#   From 576x1024 that crops ~2.5% top and bottom. Wan's 720p (720x1280) is exactly 9:16.
IMAGE_SIZE = "576x1024"
VIDEO_SIZE = (480, 832)

# The base human wears plain, close-fitting clothes so the edit has little to cover up,
# and stands facing the camera with the arms off the body so the top is not hidden.
BASE_CLOTHES = "a plain fitted white tank top, plain fitted grey shorts and plain white sneakers"
POSE = (
    "standing straight facing the camera, arms relaxed slightly away from the body, "
    "full body shot from head to shoes, centered, the whole body in frame"
)


DRESS_PROMPT = (
    "Replace all the clothes and accessories the person in image 1 is wearing or holding with "
    "the outfit shown in image 2: the top, the bottom and the accessory, with the same colors, "
    "prints, fabric and fit as in image 2. Remove anything from image 1 that is not in image 2. "
    "Keep the person's face, hair, skin tone, body shape and pose exactly the same, and keep the "
    "plain studio background and the framing of image 1. Photorealistic fashion photo."
)

TURN_PROMPT = (
    "The person slowly turns around in place, a full 360-degree turn: facing the camera, then a "
    "side profile, then the back, then the other side, ending facing the camera again. The camera "
    "is static, the whole body stays in frame from head to shoes, plain light grey studio "
    "background, smooth natural motion, the clothes stay the same."
)


def human_prompt(human: Human) -> str:
    """The base human for try-on: same measurements prompt as HW1, neutral clothes, studio, front."""
    return f"{human.prompt()}, wearing {BASE_CLOTHES}. {POSE}, {SCENES['studio']}. {STYLE}"


# ---------------------------------------------------------------- images in and out


def png_bytes(path: str | Path, max_side: int = 1536) -> bytes:
    """A phone photo as PNG bytes: rotated by its EXIF tag, RGB, no side longer than max_side."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def check_size(path: str | Path, fix: str, size: str = IMAGE_SIZE) -> None:
    """Fail before a paid request if an image isn't the fixed size: no silent crops or stretches."""
    actual = "x".join(str(side) for side in Image.open(path).size)
    if actual != size:
        raise ValueError(
            f"{Path(path).name} is {actual}, the pipeline's fixed size is {size}. {fix}"
        )


def fit_frame(path: str | Path, size: tuple[int, int]) -> bytes:
    """Center-crop to the video's aspect, then resize: Wan gets exactly the frame size it makes."""
    img = ImageOps.fit(Image.open(path).convert("RGB"), size, method=Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------- Endpoint clients


class _Endpoint:
    def __init__(self, endpoint: str, token: str | None):
        self.endpoint = endpoint.rstrip("/")
        self.token = token
        self.last_s: float | None = None

    def _post(self, route: str, data: dict, files: list, timeout: int) -> requests.Response:
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        start = time.perf_counter()
        resp = requests.post(
            f"{self.endpoint}{route}",
            headers=headers,
            data={k: str(v) for k, v in data.items() if v is not None},
            files=files,
            timeout=timeout,
            verify=certifi.where(),  # ignore REQUESTS_CA_BUNDLE, like lesson 02
        )
        self.last_s = time.perf_counter() - start
        if not resp.ok:
            raise RuntimeError(f"HTTP {resp.status_code} from {route}: {resp.text[:500]}")
        return resp


class ImageEditor(_Endpoint):
    """Qwen-Image-Edit-2511 on the vLLM-Omni template: multipart POST /v1/images/edits.

    Several images go as repeated `image` fields, in order: the prompt calls them image 1, 2, ...
    """

    def __init__(self, endpoint: str, token: str | None, spec: ImageEditSpec = QWEN_EDIT):
        super().__init__(endpoint, token)
        self.spec = spec
        self.model = spec.model

    def edit(
        self,
        images: list[str | Path],
        prompt: str,
        *,
        out: str | Path,
        seed: int | None = None,
        size: str | None = None,
        num_inference_steps: int | None = None,
        negative_prompt: str | None = None,
        timeout: int = 600,
    ) -> Path:
        files = [
            ("image", (f"image{i}.png", png_bytes(p), "image/png"))
            for i, p in enumerate(images, 1)
        ]
        data = {
            "model": self.model,
            "prompt": prompt,
            "size": size or self.spec.size,
            "output_format": self.spec.output_format,
            "response_format": "b64_json",
            "num_inference_steps": num_inference_steps or self.spec.num_inference_steps,
            "seed": self.spec.seed if seed is None else seed,
            "negative_prompt": negative_prompt,
        }
        payload = self._post("/v1/images/edits", data, files, timeout).json()
        png = base64.b64decode(payload["data"][0]["b64_json"], validate=True)
        if not png.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Expected a PNG response")
        print(f"Edited in {self.last_s:.1f} s")
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png)
        return path.resolve()


class VideoGenerator(_Endpoint):
    """Wan2.2-I2V-A14B on the vLLM-Omni template: multipart POST /v1/videos/sync, raw MP4 back.

    The first frame goes in the `input_reference` field (not `image`).
    """

    def __init__(self, endpoint: str, token: str | None, spec: VideoSpec = WAN_I2V):
        super().__init__(endpoint, token)
        self.spec = spec
        self.model = spec.model

    def generate_video(
        self,
        image: str | Path,
        prompt: str,
        *,
        out: str | Path,
        size: tuple[int, int] | None = None,
        num_frames: int | None = None,
        seed: int | None = None,
        timeout: int = 1800,
    ) -> Path:
        spec = self.spec
        width, height = size or spec.size
        num_frames = num_frames or spec.num_frames
        if (num_frames - 1) % 4:
            raise ValueError(f"Wan needs num_frames = 4k + 1 (17, 33, 49, 81), got {num_frames}")
        files = [("input_reference", ("frame.png", fit_frame(image, (width, height)), "image/png"))]
        data = {
            "model": self.model,
            "prompt": prompt,
            "size": f"{width}x{height}",
            "num_frames": num_frames,
            "fps": spec.fps,
            "num_inference_steps": spec.num_inference_steps,
            "guidance_scale": spec.guidance_scale,
            "guidance_scale_2": spec.guidance_scale_2,
            "flow_shift": spec.flow_shift,
            "boundary_ratio": spec.boundary_ratio,
            "seed": spec.seed if seed is None else seed,
        }
        video = self._post("/v1/videos/sync", data, files, timeout).content
        if video[4:8] != b"ftyp":
            raise ValueError(f"Expected an MP4 response, got {video[:200]!r}")
        print(f"Video in {self.last_s:.1f} s, {len(video) / 1e6:.1f} MB")
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(video)
        return path.resolve()


# ---------------------------------------------------------------- the three steps


class Recipe(BaseModel):
    """What one step asked for: enough to read back, and to rerun, the request."""

    step: str
    model: str
    prompt: str
    inputs: list[str]
    output: str
    seed: int | None
    size: str
    latency_s: float
    extra: dict = {}


def _update_metrics(run: Path, step: str, **fields) -> None:
    metrics_path = run / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {"steps": {}}
    metrics["steps"].setdefault(step, {}).update(fields)
    write_json(metrics_path, metrics)


def _record(run: Path, recipe: Recipe) -> None:
    (run / f"{recipe.step}.json").write_text(recipe.model_dump_json(indent=2))
    _update_metrics(run, recipe.step, model=recipe.model, latency_s=recipe.latency_s)


def record_ready(run: Path, step: str, ready_wait_s: float) -> None:
    """The step's load time: its Endpoint RUNNING -> model served (wait_ready), for the cost math."""
    _update_metrics(run, step, ready_wait_s=ready_wait_s)


def generate_human(generator: ImageGenerator, human: Human, run: Path) -> Path:
    """Step 1 (Sana): the base human, front view, neutral clothes, studio. Seed from Human."""
    prompt = human_prompt(human)
    out = generator.generate_image(prompt, out=run / "human.png", seed=human.seed, size=IMAGE_SIZE)
    _record(run, Recipe(
        step="human", model=generator.model, prompt=prompt, inputs=[], output=out.name,
        seed=human.seed, size=IMAGE_SIZE, latency_s=generator.last_s,
        extra={"human": human.model_dump(), **SANA.params},
    ))
    return out


def render(
    editor: ImageEditor,
    human_png: Path,
    outfit_photo: Path,
    run: Path,
    *,
    prompt: str = DRESS_PROMPT,
    seed: int | None = None,
) -> Path:
    """Step 2 (Qwen-Image-Edit): the human (image 1) wearing the outfit photo (image 2).

    The human must be IMAGE_SIZE, and the try-on comes out the same size, so the framing
    doesn't change between the two.
    """
    check_size(human_png, "Regenerate it with generate_human (REDO = True).")
    outfit_copy = run / f"outfit{Path(outfit_photo).suffix.lower() or '.png'}"
    if Path(outfit_photo).resolve() != outfit_copy.resolve():
        outfit_copy.write_bytes(Path(outfit_photo).read_bytes())  # the run keeps its input
    seed = editor.spec.seed if seed is None else seed
    size = IMAGE_SIZE
    out = editor.edit([human_png, outfit_copy], prompt, out=run / "tryon.png", seed=seed, size=size)
    _record(run, Recipe(
        step="tryon", model=editor.model, prompt=prompt,
        inputs=[human_png.name, outfit_copy.name], output=out.name,
        seed=seed, size=size, latency_s=editor.last_s,
        extra={"num_inference_steps": editor.spec.num_inference_steps},
    ))
    return out


def make_video(
    video: VideoGenerator,
    tryon_png: Path,
    run: Path,
    *,
    prompt: str = TURN_PROMPT,
    num_frames: int | None = None,
    seed: int | None = None,
) -> Path:
    """Step 3 (Wan2.2 I2V): the try-on image as the first frame, the person turns around."""
    # Qwen should return IMAGE_SIZE; anything else would crop unpredictably
    check_size(tryon_png, "The edit Endpoint ignored the size: check the size field in tryon.json.")
    spec = video.spec
    seed = spec.seed if seed is None else seed
    num_frames = num_frames or spec.num_frames
    out = video.generate_video(
        tryon_png, prompt, out=run / "turnaround.mp4", size=VIDEO_SIZE,
        num_frames=num_frames, seed=seed,
    )
    _record(run, Recipe(
        step="turnaround", model=video.model, prompt=prompt, inputs=[tryon_png.name],
        output=out.name, seed=seed, size=f"{VIDEO_SIZE[0]}x{VIDEO_SIZE[1]}",
        latency_s=video.last_s,
        extra={
            "num_frames": num_frames, "fps": spec.fps, "duration_s": num_frames / spec.fps,
            "num_inference_steps": spec.num_inference_steps,
            "flow_shift": spec.flow_shift, "boundary_ratio": spec.boundary_ratio,
        },
    ))
    return out
