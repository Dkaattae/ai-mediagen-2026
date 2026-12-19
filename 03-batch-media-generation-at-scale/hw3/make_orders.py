"""Build hw3-orders.csv: 200 try-on orders from the Homework 1 idea, in the course worker's format.

The course worker (Module 1 batch_inference.py) needs these columns in every row:
    id, name, age (1-18), wishlist, wish, greeting, prompt
It draws `prompt` with Sana and copies wish and greeting into card.json. Extra columns
(outfit, scene, view) are ignored by the worker; hw3.py uses them for the judge's brief.

IDs, names and ages come from the course kids.csv (Homework 3 asks to keep each row's ID).
The picture is the Homework 1 try-on: the same human from measurements, one outfit,
one scene, one view. 40 outfits x 5 rows each; scene and view rotate through all 9 pairs.

    uv run python 03-batch-media-generation-at-scale/hw3/make_orders.py
"""

import csv
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
KIDS_CSV = HERE.parents[1] / "01-consistent-media-generation-on-serverless-gpus" / "assets" / "kids.csv"
ORDERS_CSV = HERE / "hw3-orders.csv"

# Homework 1 (01-.../tryon.py): the human, scenes, views and style, word for word.
HUMAN = (
    "a fashion try-on model with long curly hair, body measurements: "
    "height 67 inches, waist 28 inches, chest 36 inches"
)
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

# The first two are the Homework 1 outfits from looks.csv.
OUTFITS = [
    "a yellow short sleeve t-shirt with a cartoon cat graphic, light wash jeans and a white crossbody handbag",
    "a navy linen blazer over a white t-shirt, black straight-leg trousers and a brown leather tote bag",
    "a red knit sweater, dark blue skinny jeans and white sneakers",
    "a black leather jacket over a grey hoodie, black jeans and black ankle boots",
    "a white button-down shirt tucked into beige chinos with a brown leather belt and loafers",
    "a green floral wrap dress with tan sandals and a straw tote bag",
    "a camel wool coat over a black turtleneck, grey trousers and black loafers",
    "a striped navy and white long sleeve top, white wide-leg trousers and red flats",
    "a denim jacket over a white sundress and white sneakers",
    "a pink oversized hoodie, black leggings and chunky white sneakers",
    "a mustard yellow cardigan over a white blouse, dark jeans and brown boots",
    "a charcoal grey suit with a light blue shirt and black oxford shoes",
    "a light blue denim shirt, khaki shorts and white canvas sneakers",
    "a burgundy velvet blazer, black silk camisole, black trousers and black heels",
    "an olive green utility jacket, white t-shirt, black jeans and tan boots",
    "a lavender pleated midi skirt, white t-shirt and white sneakers",
    "a black and white houndstooth coat, black sweater, black jeans and black boots",
    "an orange linen shirt, white linen trousers and brown sandals",
    "a cream cable knit sweater, brown corduroy trousers and white sneakers",
    "a red plaid flannel shirt over a black t-shirt, blue jeans and brown work boots",
    "a teal satin slip dress with a black denim jacket and black ankle boots",
    "a grey sweatshirt, black joggers and grey running shoes",
    "a white tennis dress with a green zip-up track jacket and white sneakers",
    "a navy peacoat, cream scarf, dark jeans and brown leather boots",
    "a sky blue polo shirt, white shorts and navy boat shoes",
    "a black jumpsuit with a gold belt and black sandals",
    "a coral off-shoulder top, light denim shorts and tan espadrilles",
    "a brown suede jacket over a cream turtleneck, dark green trousers and brown boots",
    "a white linen sundress with a wide-brimmed straw hat and brown sandals",
    "a black puffer jacket, grey knit beanie, black jeans and white sneakers",
    "a yellow raincoat over a navy sweater, dark jeans and green rain boots",
    "a light grey blazer, white t-shirt, light blue jeans and white sneakers",
    "a purple hoodie with a white graphic print, grey cargo pants and black sneakers",
    "a beige trench coat over a white shirt, navy trousers and black loafers",
    "a green and white striped rugby shirt, beige chinos and white sneakers",
    "a black blazer dress with black tights and black ankle boots",
    "a pastel blue knit vest over a white shirt, grey pleated trousers and brown loafers",
    "a red sundress with white polka dots and white sandals",
    "a forest green parka, black jeans and brown hiking boots",
    "a white cropped jacket, matching white trousers and beige heels",
]
ROWS_PER_OUTFIT = 5
PAIRS = list(product(SCENES, VIEWS))  # 9 (scene, view) pairs


def build_orders(kids: list[dict[str, str]]) -> list[dict[str, str]]:
    if len(kids) != len(OUTFITS) * ROWS_PER_OUTFIT:
        raise ValueError(f"Expected {len(OUTFITS) * ROWS_PER_OUTFIT} kids rows, got {len(kids)}")
    orders = []
    for i, kid in enumerate(kids):
        outfit = OUTFITS[i // ROWS_PER_OUTFIT]
        scene, view = PAIRS[i % len(PAIRS)]
        prompt = f"{HUMAN}, wearing {outfit}. {VIEWS[view]}, {SCENES[scene]}. {STYLE}"
        orders.append(
            {
                "id": kid["id"],
                "name": kid["name"],
                "age": kid["age"],
                "wishlist": outfit,
                "wish": f"Try-on look for {kid['name']}: {outfit}, {scene}, {view} view.",
                "greeting": f"Hi {kid['name']}, here is your {scene} look from the {view}.",
                "prompt": prompt,
                "outfit": outfit,
                "scene": scene,
                "view": view,
            }
        )
    return orders


def main() -> None:
    with KIDS_CSV.open(newline="", encoding="utf-8") as stream:
        kids = list(csv.DictReader(stream))
    orders = build_orders(kids)
    with ORDERS_CSV.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(orders[0]))
        writer.writeheader()
        writer.writerows(orders)
    print(f"Wrote {len(orders)} orders to {ORDERS_CSV}")


if __name__ == "__main__":
    main()
