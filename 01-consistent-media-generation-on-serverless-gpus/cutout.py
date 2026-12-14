"""Cut clothes photos out of their background, locally: no GPU, no Endpoint, no cost.

A segmentation model (rembg, BiRefNet by default) predicts a mask of the clothes. The clothes
pixels are kept as they are, nothing is redrawn. For each photo it writes, next to each other:

    <name>-cutout.png   transparent background (RGBA)
    <name>-white.png    the same on plain white, cropped to the clothes with a margin

The white version is the one to give Qwen: a carpet, floor or door in the outfit photo is an
input too, and an edit model may copy it into the try-on.

    uv run --with "rembg[cpu]" python cutout.py photo1.jpg photo2.jpg --out runs/outfits
    uv run --with "rembg[cpu]" python cutout.py ~/Desktop/outfits/ --out runs/outfits
"""
from __future__ import annotations

from pathlib import Path

import typer
from PIL import Image, ImageOps

PHOTO_TYPES = {".jpg", ".jpeg", ".png", ".heic", ".webp"}


def photos_in(paths: list[Path]) -> list[Path]:
    """Files as given, and the photos inside any folder, sorted."""
    found: list[Path] = []
    for p in paths:
        if p.is_dir():
            found += sorted(f for f in p.iterdir() if f.suffix.lower() in PHOTO_TYPES)
        else:
            found.append(p)
    return found


def on_white(cut: Image.Image, margin: float) -> Image.Image:
    """The RGBA cutout flattened onto white and cropped to the clothes plus a margin."""
    box = cut.getchannel("A").point(lambda a: 255 if a > 16 else 0).getbbox()
    if box is None:
        raise ValueError("the mask is empty: nothing was found in the photo")
    pad = int(margin * max(box[2] - box[0], box[3] - box[1]))
    box = (
        max(box[0] - pad, 0), max(box[1] - pad, 0),
        min(box[2] + pad, cut.width), min(box[3] + pad, cut.height),
    )
    white = Image.new("RGBA", cut.size, (255, 255, 255, 255))
    return Image.alpha_composite(white, cut).convert("RGB").crop(box)


def main(
    paths: list[Path] = typer.Argument(..., help="Photos, or folders of photos."),
    out: Path = typer.Option(Path("runs/outfits"), help="Folder for the results."),
    model: str = typer.Option("birefnet-general", help="rembg model; u2net is faster, rougher."),
    margin: float = typer.Option(0.04, help="White margin around the clothes, share of the long side."),
    max_side: int = typer.Option(2048, help="Shrink bigger photos to this long side first."),
) -> None:
    from rembg import new_session, remove  # imported here: only this script needs it

    session = new_session(model)
    out.mkdir(parents=True, exist_ok=True)
    for photo in photos_in(paths):
        img = ImageOps.exif_transpose(Image.open(photo)).convert("RGB")
        img.thumbnail((max_side, max_side))
        cut = remove(img, session=session)
        stem = photo.stem
        cut.save(out / f"{stem}-cutout.png")
        on_white(cut, margin).save(out / f"{stem}-white.png")
        print(f"{photo.name} -> {stem}-cutout.png, {stem}-white.png")


if __name__ == "__main__":
    typer.run(main)
