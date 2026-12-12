<p align="center">
  <img src="../images/module-2-cover.png" alt="Module 2, Make it intelligent: Multi-Agent Media Workflows. The agent loop, GPU models as typed tools, long-running tools, planner, generator and reviewer. You ship Homework 2: Media Agent" width="100%">
</p>

# Module 2: Multi-Agent Media Workflows

Welcome to Module 2 of Production AI Agents for Generative Media! This week we make it intelligent: give an agent GPU workloads as tools, let it start and stop the GPUs it needs, make keyframe options in a Job, and add a reviewer that sends a keyframe back for regeneration before any video is made.

> [!NOTE]
> This module builds on Module 1: the Endpoints, Jobs, Object Storage bucket and cost terms from [1.4](../01-consistent-media-generation-on-serverless-gpus/04-serving-vs-batch.md) and [1.5](../01-consistent-media-generation-on-serverless-gpus/05-measuring-costs.md). The agent's LLM runs on [Nebius Token Factory](https://docs.tokenfactory.nebius.com/quickstart), an OpenAI-compatible API.

> [!WARNING]
> Make sure you stop or delete your resources (Endpoints, Jobs) when you finish the module to avoid charges. An Endpoint bills while it's RUNNING, even when the agent isn't calling it. Video is the most expensive asset: keep the fast path to two videos or fewer.

<p align="center">
  <img src="../images/diagram-agent-gpu-tools.png" alt="A CPU agent with planner, generator and reviewer calls GPU models as typed tools: image, voice, video and speech to text. Those tools run on Serverless AI Endpoints and Jobs, and results go to object storage" width="100%">
</p>

## What you will learn

By the end of this module, you will be able to:

* Build a media agent with [PydanticAI](https://pydantic.dev/docs/ai/) that uses image and video models on Serverless AI as tools, and see every tool call it makes
* Let the agent start GPU Endpoints with the models it needs and stop them when it's done, and make sure your code stops and deletes them even when the agent run breaks
* Make several keyframe options in one Serverless Job, so the start and the model load are paid once for all the options, and create it again only when Nebius took the spot GPU back
* Add a separate reviewer agent with a typed verdict, test it on images with known verdicts, and enforce in code that only a keyframe that passed becomes a video

Default path for the whole module:

- one [PydanticAI](https://pydantic.dev/docs/ai/) agent on [Nebius Token Factory](https://docs.tokenfactory.nebius.com/quickstart)
- the [Sana](https://github.com/nebius/serverless-ai-cookbook/blob/main/templates/endpoint-sana/README.md) Endpoint for images
- [Wan2.2-I2V-A14B](https://github.com/nebius/serverless-ai-cookbook/blob/main/templates/endpoint-wan22-i2v-a14b/README.md) for video: on an Endpoint in 2.1–2.2; 2.4 replays a recorded clip

2.1 and 2.2 continue in one Jupyter notebook. 2.3 and 2.4 each have their own notebook, [`code/03-gpu-tools.ipynb`](code/03-gpu-tools.ipynb) and [`code/04-judge-loop.ipynb`](code/04-judge-loop.ipynb).

## Lessons

* [2.1 Environment Preparation](01-environment-preparation.md) - Set up the Sana and Wan2.2 Endpoints and generate a keyframe image and a video from it with `gen.py`.
* [2.2 Creating the Media Agent](02-agent.md) - Give a PydanticAI agent the image and video tools, print its tool calls, and let it look at the image before it makes the video.
* [2.3 Starting and Stopping GPUs from the Agent](03-gpu-tools.md) - Give the agent tools to start a Sana Endpoint and stop it when it's done, clean it up in code when a run breaks, and let the agent make keyframe options in one Job.
* [2.4 Review Images Before Making a Video](04-judge-loop.md) - Test an image judge on images with known verdicts, give it to the media agent as a tool, and enforce in code that only a keyframe that passed becomes a video.

## Homework 2: Media Agent

Turn your Homework 1 generator into an agent with a judge.

* Run your model as a GPU tool on a Serverless Endpoint or Job, as in 2.3, and report the tool calls and the time for one asset
* Test the judge on at least 4 assets you labelled yourself, as in 2.4, and report how many it got right
* Generate 5 assets with at most 2 retries each, and report the generations, the pass rate and the cost per accepted asset

Questions and submission: [homework.md](../cohorts/2026/homework/02-multi-agent-media-workflows/homework.md).

## Module structure

One page per lesson at the module root. The code you download in the lessons is in `code/`.

```text
02-multi-agent-media-workflows/
├── README.md
├── 01-environment-preparation.md
├── 02-agent.md
├── 03-gpu-tools.md
├── 04-judge-loop.md
├── assets/
│   └── judge-fixtures/             # 2.4: Module 1 images and a clip the generation tools replay
└── code/
    ├── .env.example                # what goes into your .env
    ├── gen.py                      # 2.1: ImageGenerator and VideoGenerator for the Sana and Wan2.2 Endpoints
    ├── 03-gpu-tools.ipynb          # 2.3: the lesson's notebook
    ├── 04-judge-loop.ipynb         # 2.4: the lesson's notebook
    ├── agent_utils.py              # 2.3, 2.4: the model from 2.2, the tool-call logger, an image gallery
    ├── gpu_utils.py                # 2.3: leftover Endpoints and Jobs, bucket copies
    └── job_gen.py                  # 2.3: the script the Job runs to make keyframe options
```

## Setup

Do this once, before the module.

1. **Module 1 setup:** a Nebius account with credits, the [Nebius CLI](https://docs.nebius.com/cli/install), an Object Storage bucket and the AWS CLI configured for it. See [1.4](../01-consistent-media-generation-on-serverless-gpus/04-serving-vs-batch.md#set-up-the-cli-and-the-bucket). You need the CLI and the bucket from 2.3 on.
2. **A Token Factory API key** from [Nebius Token Factory](https://docs.tokenfactory.nebius.com/quickstart), for 2.2.

Lesson 2.1 creates the project with `uv init` and downloads `gen.py`. 2.3 and 2.4 make one card, Emma's animated Christmas card from Module 1, lesson 1.4. 2.3 adds [`nebius-serverless`](https://mnrozhkov.github.io/nebius-serverless/) with `uv add` and downloads `gpu_utils.py`, `job_gen.py`, `agent_utils.py` and its notebook next to it. Your `.env` grows lesson by lesson; [`code/.env.example`](code/.env.example) shows all of it.

From 2.3 on, the agent creates the Endpoints and your code deletes them. Still check at the end of every session that nothing is `RUNNING`:

```bash
nebius ai endpoint list
nebius ai job list
```

# Community Notes

Did you take notes? You can share them here:

* Add your notes here!
