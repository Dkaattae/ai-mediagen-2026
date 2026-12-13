# Homework 2: answers and how they were run

Run on 2026-12-12. All six questions were run as Python scripts built from the cells of `code/03-gpu-tools.ipynb` and `code/04-judge-loop.ipynb`, with the edits each question asks for. The notebooks themselves weren't changed and have no outputs.

**One change from the course:** the Nebius project is in us-central1, which has no H100. `gpu="h100"` fails with `no compatible hardware offer for h100:1`, so the GPU runs (Q1, Q2) used `gpu="h200"` with the same container images. Q3 still uses the H100 spot price the question gives, $2.07/h.

| Q | Question | Answer |
|---|---|---|
| 1 | Tool calls of the section 1 media agent (2.3) | **3** |
| 2 | Images the Jobs made, asking for 6 prompts (2.3) | **4** |
| 3 | Cost of one image from the Q2 Job | **≈ $0.03** |
| 4 | Images that got PASS with "Must not show: people or faces" (2.4) | **2 of 3** |
| 5 | Verdicts matching the reference, 5 runs × 3 images, full brief (2.4) | **15 of 15** |
| 6 | `len(card.reviews)` with `Card(max_batches=1)` (2.4) | **2** |

---

## Q1. Section 1 of 2.3: an Endpoint the agent starts and stops

**What ran:** the setup, `start_endpoint`, `stop_endpoint`/`stop_endpoints`, `generate_image` and `media_agent` cells, then

```python
try:
    result = await media_agent.run(IDEA, event_stream_handler=NamedCallback(media_agent))
finally:
    stop_endpoints()
```

with the notebook's new idea (Leo's red bicycle birthday card). Afterwards, `delete_agent_endpoints()` removed the `agent-sana-...` Endpoint.

**Tool calls:**

```
TOOL CALL (media_agent): start_endpoint({"model": "sana"})
TOOL CALL (media_agent): generate_image({"prompt": "Whimsical children's-book illustration, ... red child's bicycle with a big fluffy red ribbon bow ..."})
TOOL CALL (media_agent): stop_endpoint({"model": "sana"})
```

**Answer: 3.** The agent followed its instructions: start, generate once, stop. `finally: stop_endpoints()` found nothing left to stop. The run took 394 s, mostly starting the Endpoint (VM, container pull, model download). Keyframe: `code/out/quickstart/qwen_20261212-175041_vzo.png`.

A first attempt with `gpu="h100"` stopped at the first call, `start_endpoint`, because Nebius refused the Endpoint. Nothing was created. The answer comes from the H200 run.

## Q2. Section 2 of 2.3: asking for more than MAX_OPTIONS

**What ran:** the Job tool `generate_keyframe_options` (`MAX_OPTIONS = 4`, `gpu="h200"`) and the Job agent, with the first line of `job_instructions` changed to "Write 6 different prompts for the idea ...". Any unfinished Job is cancelled in `finally`, then deleted.

**Tool calls:**

```
TOOL CALL (job_agent): generate_keyframe_options({"prompts": [6 prompts]})   -> ModelRetry "Send between 1 and 4 prompts.", no Job
TOOL CALL (job_agent): generate_keyframe_options({"prompts": [4 prompts]})   -> Job images-20261212-175437-1, COMPLETED
```

**Answer: 4** (`len(options) == 4`). The tool refuses more than 4 prompts before it creates a Job, so the first call cost nothing. The agent cut its list to 4 and one Job made 4 images: `code/out/jobs/images-20261212-175437/image-0.png` … `image-3.png`. The run took 247 s.

## Q3. Cost of one image from the Q2 Job

```python
job_cost = seconds / 3600 * 2.07
cost_per_image = job_cost / len(paths)
```

`seconds` is measured inside `generate_keyframe_options`, from just before the Job is created until `job.wait()` returns. It isn't the 247 s of the whole agent run, which also includes the LLM calls.

The script didn't print `seconds`, so it comes from Nebius's record of the Job: created at 23:54:38 UTC, finished at 23:58:07 UTC, **≈ 209 s**. The tool's own value is a few seconds more, because `job.wait()` checks every 10 s.

209 / 3600 × 2.07 / 4 = **$0.030 per image**, and 220 s also rounds to $0.03. `len(paths)` is 4.

Of those ~209 s, the Job ran for only 60 s: 49 s loading Sana, then about 0.6 s per image after the first (`metrics.json`). The rest was GPU provisioning and pulling the image, so startup is most of the cost per image. For the exact printed value, add `print(f"{seconds:.0f} s")` to the tool and run it again, which costs about $0.12 for one more Job.

## Q4. 2.4: a brief without the text rule

**What ran:** the brief with

```
Must not show: people or faces
```

then `Review`, `IMAGE_JUDGE`/`image_judge_for` and `judge`, with
`image_judge = image_judge_for(token_factory_model(MODEL_NAME))` (`zai-org/GLM-5.3-Flash`), and one judge call per image in `CASES`.

| Image | Reference | Verdict |
|---|---|---|
| `02-first-image.png` | PASS | PASS |
| `2b_gift_under_stars.webp` | RETRY | RETRY: a girl with a visible face |
| `h100_k01_illustration.png` | RETRY | **PASS** |

**Answer: 2 of 3.** `h100_k01_illustration.png` was labelled RETRY only because of the signature in its bottom-right corner. Without "readable text or letters" in the brief, the judge isn't asked about text, so it passes. The judge checks only what the brief says.

## Q5. 2.4: the full brief, 5 runs per image

**What ran:** the original brief

```
Must not show: people or faces, readable text or letters, logos or brand names
```

and the same judge on `MODEL_NAME`, using the question's loop:

```python
matches = 0
for name, expected in CASES.items():
    for _ in range(5):
        result = await judge(image_judge, FIXTURES / name)
        matches += result.output.verdict == expected
```

| Image | Reference | 5 verdicts |
|---|---|---|
| `02-first-image.png` | PASS | PASS ×5 |
| `2b_gift_under_stars.webp` | RETRY | RETRY ×5 |
| `h100_k01_illustration.png` | RETRY | RETRY ×5 |

**Answer: 15 of 15.** With the text rule back, the judge caught the signature every time and was consistent across runs. LLM verdicts aren't deterministic, so another run could differ.

## Q6. 2.4: the review-and-retry loop with one batch

**What ran:** the replay tools (`generate_keyframe_options`, `review_image`, `gate`, `generate_video`), the section 4 `media_agent` with the full brief and the judge on `MODEL_NAME`, then

```python
card = Card(max_batches=1)
result = await media_agent.run(brief, deps=card, event_stream_handler=NamedCallback(media_agent))
```

**Tool calls:**

```
TOOL CALL (media_agent): generate_keyframe_options({"prompts": [...]})              -> 2b_gift_under_stars.webp, h100_k01_illustration.png
TOOL CALL (media_agent): review_image({"image": "2b_gift_under_stars.webp"})        -> RETRY (a girl's face)
TOOL CALL (media_agent): review_image({"image": "h100_k01_illustration.png"})       -> RETRY (signature, readable letters)
TOOL CALL (media_agent): generate_keyframe_options({"prompts": [fixed prompts]})   -> "Stop: no keyframe batches left ..."
```

No `generate_video` call, `card.clips` is `None`, and the agent told the user why there is no video.

**Answer: 2.** The only batch had two images, and each was reviewed once. The second batch was refused, so nothing more got reviewed, and without a PASS the gate would refuse a video anyway.

---

## Generated files

Paths are relative to `02-multi-agent-media-workflows/`. The `qwen_` prefix on the Sana images is just `gen.py`'s default filename prefix.

| File | Made by | What it is |
|---|---|---|
| `code/out/quickstart/qwen_20261212-172819_8m5.png` | 2.1 setup, Sana Endpoint (`sana-endpoint-1`) | 832×480 keyframe: a woman in a red dress walking on a beach at golden hour (4.9 s) |
| `code/out/quickstart/wan_20261212-173107_2nu.mp4` | 2.1 setup, Wan2.2-I2V Endpoint (`wan22-i2v-a14b-endpoint-5`) | 5 s clip at 16 fps animated from the beach keyframe (40.1 s) |
| `code/out/quickstart/qwen_20261212-175041_vzo.png` | **Q1**, the agent's `agent-sana-20261212-174457` Endpoint | Leo's keyframe: red bicycle with a bow, balloons, fence, watercolor style |
| `code/out/jobs/images-20261212-175437/image-0.png` … `image-3.png` | **Q2/Q3**, Job `images-20261212-175437-1` | The 4 keyframe options for Leo's card, one per prompt |
| `code/out/jobs/images-20261212-175437/request.json` | Q2 | The prompts and size sent to the Job |
| `code/out/jobs/images-20261212-175437/metrics.json` | Q2/Q3 | The Job's timing: `load_s` 48.9, `latency_s` [5.8, 0.6, 0.6, 0.6] |

Q4–Q6 generated nothing new. The judge reviewed the prepared fixtures in `assets/judge-fixtures/` (`02-first-image.png`, `2b_gift_under_stars.webp`, `h100_k01_illustration.png`). In Q6 the replay would have returned `h100_k01_clip.mp4`, but no keyframe passed, so no video was made.

## Cleanup

`nebius ai endpoint list` and `nebius ai job list` after the runs:

| Resource | State |
|---|---|
| `sana-endpoint-1`, `wan22-i2v-a14b-endpoint-5`, `qwen-image-edit-2511-endpoint-9` (made by hand for 2.1) | STOPPED |
| Job `images-20261212-175437-1` | COMPLETED |

Nothing is running. The agent's `agent-sana-...` Endpoint was deleted.
