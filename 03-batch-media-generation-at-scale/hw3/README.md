# Homework 3: 200 try-on pictures on Spot Jobs

My Homework 1 idea at batch scale: the same human (built from measurements) in one outfit, one
scene and one view per order. Instructions: [`../homework.md`](../homework.md).

| File | What it is |
|---|---|
| `make_orders.py` | Builds `hw3-orders.csv` from the course `kids.csv` IDs, names and ages plus the HW1 prompt parts |
| `hw3-orders.csv` | 200 orders: 40 outfits × 5 rows, rotating through 3 scenes × 3 views |
| `hw3.py` | The run: interrupt and resume `g01`, then the other groups; judge, limits and `summary.json` |
| `nb-hw3.ipynb` | The notebook to run it |
| `summary.json` | Written at the end of the run; submit this |

It reuses the lesson code in `../code`: the course worker image, `SpotBatch` (3.1), the pausing
worker and fingerprints (3.2), `review_picture` with my own brief (3.3) and the limits idea (3.4).

## Run

```bash
cd ~/Developer/personal/ai-mediagen-2026
export BUCKET="your-course-bucket"
uv run --extra notebooks jupyter lab
```

Open `03-batch-media-generation-at-scale/hw3/nb-hw3.ipynb`. Set the Spot price and the date you checked it,
and set the limits. Run the cells down to **Check your account** (nothing is submitted). Then
run the **Run** cell.

## What happens

1. `g01` (k01–k25) goes to the pausing worker. After 5 saved PNGs, the notebook cancels it and
   records their fingerprints in `before-resume.json`.
2. `g01-resume` gets only the 20 missing orders. The notebook reads which IDs it actually drew
   from its `metrics_batch.json` and checks that the 5 originals did not change.
3. `g02`–`g08` run one after another (`parallel = 1`) with the regular worker.
4. After each Job, the judge (Gemma 3 27B) reviews that Job's PNGs. Before the next Job, the run
   stops if it would go over the budget or the deadline, or if the pass rate is below the minimum.

With 8 groups of 25 on one GPU, expect roughly 9 Jobs, about an hour, and about $3.50 at
$2.50/h H200 Spot (us-central1, 2026-12-18). Startup (~7 min per Job) is most of the cost.

The `name` and `age` columns are kept from `kids.csv` only because the course worker requires
them. They don't affect the picture.
