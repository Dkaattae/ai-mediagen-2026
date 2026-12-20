# Plan: three-view try-on and a stitched turnaround

Status: 2026-12-19, first-and-last-frame turnaround works (option 1, see the update below).
Accepted with a little shake left. Started 2026-12-12.

## Update 2026-12-19: first and last frame, done

Run `runs/tryon-photo/ponytail/flf` (bucket: `runs/01-consistent-media-generation-on-serverless-gpus/flf-turnaround-1/`).
Script `flf_turnaround.py`, as a Spot Job on the course worker image (H200, us-central1).

- **Wan2.2 can do first and last frame in diffusers.** `WanImageToVideoPipeline(image=..., last_image=...)`
  with `Wan-AI/Wan2.2-I2V-A14B-Diffusers` works in the worker image's diffusers 0.39.0. Only
  the Endpoint's HTTP API can't take a last frame.
- Clips: A front s9 → back s7, B back s7 → front s9, 41 frames each, 480×832, 20 steps,
  guidance 1.0, flow_shift 12 (the Endpoint baseline's settings), video seeds 0 and 1.
  `stitch_turnaround.py` joins every A with every B (dropping B's first frame) into 81 frames,
  about 5 s at 16 fps.
- **Full 360 with B seed 0.** A0-B0 and A1-B0 turn past her left side (yellow sleeve), then the
  back, then her right side (pink sleeve) to the front. B seed 1 turns back past the left side:
  180 and back again. The prompt's direction words didn't decide it (both A seeds went past her
  left, not the right side the prompt asked for). The seed did.
- **Better than the single-image baseline:** the back matches `outfit-back.jpg` (green yoke,
  light blue panel), the bag stays at her right hip, and it ends exactly on the front try-on, so
  it loops.
- **Shake in clip B seed 0:** Wan held frames still and then jumped, about 15 times in that clip
  (frame-to-frame difference 1, 1, 10, 1, 16, ...). Clip A is smooth. `smooth_video.py` removes
  the held frames and motion-interpolates the gaps (ffmpeg `minterpolate`), same 81 frames:
  `turnaround-A0-B0-smooth.mp4`. Better, a little shake and some ghosting on the sleeves remain.
  **Accepted for now.**
- Jeans look darker grey from the back. That comes from the back key frame (back s7), not the
  video model: fix it in the try-on, not the video.
- Time: 842 s loading the weights (downloaded without `HF_TOKEN`), then **32 s per clip**.
  Job 20 min, about $1.30 at $3.88/h H200 Spot (2026-12-19). Two failed tries first, about
  $2.40: the 100 GiB disk was too small for the weights (use 300 GiB), and an MP4 can't be
  written in place on the bucket mount (write to local temp, then copy).

### Next (not run)

- [ ] More B seeds (6–8) in one Job, and pick one that is smooth *and* keeps turning. A judge
      check: the sleeve that shows in B's middle frames is pink (the right side), not yellow.
- [ ] Try 30–40 steps and guidance about 3.5 instead of the Endpoint's 20 / 1.0. The fast
      settings are the likely cause of the held frames.
- [ ] Once Wan2.2 is the settled choice: store its weights in the bucket at a pinned revision
      and load with `local_files_only=True`, so a Job stops spending ~14 min downloading.
- [ ] Fix the jeans color in the back key frame before the next video.

## Update 2026-12-13: front and back only

Run `runs/tryon-photo/ponytail`: new human (long straight black hair in a high ponytail, a
`build` phrase for slim, long-legged proportions), seed 7. Outfit photos cut out to white with
`cutout.py` (rembg, BiRefNet).

- Model views: left side (frame 30) and back (frame 44) from a Wan turnaround of `human.png`,
  video seed 0. The turn went front → left side → back and reversed, as before.
- Try-on, seeds 7-10 per view (`tryon/grid.png`): front and back work, the sides don't (pose,
  framing and face drift with three input images and a soft video frame as image 1).
- **Decision: no side try-ons.** Key frames are the front and back try-ons only; the video
  infers the sides. Seeds are picked per view: **front s9, back s7** (both put the bag at her
  right hip, so that is the rule now, not the left hip).
- This needs a first-and-last-frame clip (front → back, then back → front), which the
  Endpoint's `/v1/videos` can't take (see Open questions).

### Next: two video options to try (option 1 done 2026-12-19, see above)

Key frames: `tryon/front-s9.png` and `tryon/back-s7.png` in `runs/tryon-photo/ponytail`.

1. **First and last frame, as a Job with diffusers (preferred).** `WanImageToVideoPipeline`
   takes a `last_image`, and the module 1 worker image already has diffusers.
   - Clip A: front s9 → back s7, 41 frames. Clip B: back s7 → front s9, 41 frames. Stitch them,
     sharing the back frame: 81 frames, about 5 s at 16 fps.
   - First check that `last_image` works with the Wan2.2-I2V-A14B checkpoint in the image's
     diffusers version.
   - Risk: clip B can turn back the way clip A came. Prompt "keeps turning in the same
     direction, never turning back" and try 2 video seeds.
   - Cost estimate: weight loading plus about 2 min of video, about $0.50-0.70 (H200 spot).
2. **Front only, on the current Endpoint (fallback).** Wan I2V from front s9, like the
   baseline. Cheaper and already works, but Wan invents the back, so `back-s7.png` isn't used.
   Use it as the comparison for option 1.

## Why

Run `runs/tryon-photo/dev` (one front outfit photo, Qwen-Image-Edit-2511, seeds 7-10):

- The front try-on works. Seed 7 is the best: crossbody bag as in the photo, cropped jeans.
- Qwen can't infer the back from the front. Asked for a back view, it covers the face with hair
  and keeps the front of the body (buttons, pocket, bag). Seed 9 didn't turn at all.
- The side view doesn't need its own clothes photo. The back does.
- A long, prompt-only video with a lot of character motion comes out awkward. What works is
  anchoring the video to images we already trust and letting the model fill in short gaps.

## Baseline: seed 7, one image to video (done 2026-12-12)

`runs/tryon-photo/dev/turnaround.mp4`: Wan2.2 I2V, `tryon-s7.png` as the first frame, 81 frames
at 16 fps, video seed 0. Nine frames are tiled in `turnaround-frames.png`.

- It turns: front (held about 1.5 s), three-quarter, side, back, then back to the front. The
  last stretch looks like the turn reversing, not finishing a 360. Check that in the video.
- The back is much better than Qwen's back view: sleeve colors on the correct sides, the bag
  moves to the hip, the hair covers the back of the head. The shirt's back panel is invented as
  plain green, because the model never saw it.
- Time: 203 s to `RUNNING` + 579 s loading the ~35 GB weights (no `HF_TOKEN`) + **57.5 s** for
  the clip = 954 s billed.
- That makes Option A for the model views (frames from a Wan turnaround) look promising.

### Problem: 180 and back, not 360

The baseline turns to the back and then reverses, instead of continuing through the other side.
Image-to-video models tend to go back toward the first frame, and the prompt's "then the other
side" doesn't say which way.

- Key frames alone don't fix it. A clip from the back to the front can go either way.
- **Add a fourth key frame: the other side** (right profile). Then the clips are front → left
  side → back → right side → front, and each 90-degree clip has only one way to go.
- Don't mirror the left side to get the right. This outfit isn't symmetric (pink and yellow
  sleeves, a bag on one side), so a mirrored image puts them on the wrong sides.
- A cheap test first: try prompt wordings in one warm Wan session, about 1 min a clip.
  - "rotates continuously in one direction, like on a turntable"
  - "keeps turning to her left, never turning back"
  - a few video seeds

  It's the agent loop on a small scale.

## Inputs to add

- `outfit-back.jpg`: the back of the clothes, laid out like the front photo. **Clothes inputs
  are only front and back.** The sides are inferred.
- **Four model views** of the same human: front, left side, back and right side. The fourth one
  (the other side) makes the 360 go one way (see above).
- The outfit is asymmetric on purpose (pink sleeve on her right arm, yellow on her left, bag on
  one side), to test whether the left and right sides come out correct.

## Steps

1. **Model views.** Generate the human in front, left side, back and right side views.
   - Option A (try first): a Wan2.2 turnaround of the plain-clothes `human.png`; take the side
     and back frames from it. Same person by construction.
   - Option B: Sana with the same seed and a view in the prompt. Hair and body shape may drift.
   - Plain clothes are close to symmetric, so a mirrored side view could be fine for the human.
     Never mirror after the try-on.
2. **Try-on per view**, seed 7:
   - front view + front outfit photo
   - back view + back outfit photo
   - left side and right side + both photos (front and back). The model infers which sleeve
     shows from each side.
3. **Scene, fixed for every view and clip.** The prompts already exist in `tryon.py`: `SCENES`
   (city, beach, studio), `VIEWS` (front, side, back) and `STYLE`. In `tryon_photo.py` today,
   the scene is only part of the Sana human prompt (`SCENES["studio"]`). There is no separate
   scene step yet.
   - A fixed prompt and seed in an *edit* model doesn't give the same background for different
     input images, because the output depends on the input too. So fixing the prompt and seed
     won't keep the scene identical across views.
   - Instead, make the scene once as an image: a Sana background plate with no person, from the
     scene prompt and a fixed seed. Then every view uses that same image: as an extra Qwen input
     ("put the person from image 1 in the scene of image 2"), or by cutting the person out and
     pasting them onto it. Every key frame then has a pixel-identical background, so the clips
     match at the seams.
4. **Check the key frames before any video (the week 2 judge).** A video costs a warm Wan
   Endpoint and about 1 min a clip, so check the 4 dressed views first and regenerate the bad
   ones. Concrete checks for this outfit:
   - **Left side** (her left toward the camera): the **yellow** sleeve shows.
   - **Right side**: the **pink** sleeve shows.
   - **Back**: matches `outfit-back.jpg`, and the sleeve colors are swapped compared with the
     front (yellow on the image's left, pink on its right).
   - All views: same face, hair and body. Same background plate. The bag is on the same side of
     the body.
   - Only key frames that pass go to the video. Wan's back in the baseline already put the
     sleeves on the correct sides.
5. **Video from the four views**, as four clips stitched together (below).

## Frame budget: 7 / 4 / 7, scaled from 18 to 81 (first idea, three views)

The idea, in an 18-frame clip: the first 7 frames on the front view, the next 4 on the side and
the last 7 on the back. Wan2.2 makes 81 frames at 16 fps (about 5 s), and each clip must be
4k + 1 frames long.

| Segment | Share of 18 | Of 81 (exact) | Clip length (4k + 1) | Time at 16 fps |
|---|---|---|---|---|
| Front | 7 | 31.5 | 33 | about 2.1 s |
| Side  | 4 | 18.0 | 17 | about 1.1 s |
| Back  | 7 | 31.5 | 33 | about 2.1 s |

Neighboring clips share their boundary frame. So 33 + 17 + 33 = 83 minus 2 shared frames = 81.

### With four views (current plan)

Front and back get the longer clips, the sides the shorter ones, as in 7 / 4 / 7:

| Clip | Frames | First frame | Last frame |
|---|---|---|---|
| A | 25 | front | left side |
| B | 17 | left side | back |
| C | 25 | back | right side |
| D | 17 | right side | front |

25 + 17 + 25 + 17 = 84 minus 3 shared frames = 81, about 5 s at 16 fps. Each clip is a 90-degree
turn, so it can't reverse. The split is easy to change; each clip just needs 4k + 1 frames.

## Clips: key frames, not blocks of frames (first idea, three views)

Don't repeat a still image for N frames: that gives a slideshow with jump cuts. Fix each view
at the start or end of a clip, and let the model make the motion in between:

| Clip | Frames | First frame | Last frame |
|---|---|---|---|
| A | 33 | front try-on | side try-on |
| B | 17 | side try-on | back try-on |
| C | 33 | back try-on | to decide: hold on the back, or turn on to the front for a full 360 |

This needs a first-and-last-frame model. The current Wan2.2-I2V Endpoint takes only a first frame
(`input_reference`).

## Open questions

- ~~Does the vLLM-Omni Wan2.2 template take a last frame?~~ Checked 2026-12-12: **the model can,
  the HTTP API can't.** The template runs `vllm/vllm-omni:v0.24.0`.
  - `pipeline_wan2_2_i2v.py` reads `multi_modal_data["last_image"]`. That's first and last frame.
  - `/v1/videos` (`serving_video.py`) only puts `image` (from `input_reference`), `video` or
    `audio` into `multi_modal_data`. It accepts only one reference. `extra_params` goes to
    `extra_args`, not to the images. It's the same in v0.24.1 and v0.26.0.
  - Routes that work: (a) the offline script
    `examples/offline_inference/image_to_video/image_to_video.py --image ... --last-image ...`,
    run as a Job (fits lesson 04), or (b) a custom image with a few lines patched into
    `serving_video.py` to read a second upload as `last_image`. Neither tried yet.
  - Also in vLLM-Omni: Wan VACE (`pipeline_wan2_2_vace.py`) takes first and last frame, masks
    and reference images. It's the "template motion" option if the key-frame clips look
    awkward.
- What clip C ends on: back, or front.
- Seams between clips: turning speed, lighting and color may jump where the clips meet.
- Is it worth it: compare against the single-image seed 7 turnaround.
