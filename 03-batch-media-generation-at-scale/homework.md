## Homework 3: Factory Scale Challenge

> [!NOTE]
> You need a Nebius project with credits, an Object Storage bucket, and a Token Factory key for the picture judge. Check your account and Spot quota before submitting Jobs. [Module 3 setup](../../../../03-batch-media-generation-at-scale/README.md#run-from-your-own-nebius-account)

Generate **one illustration per order for 200 orders**. Use the Spot quota you already have. One available GPU is enough. Partway through a Job, stop the worker. Can a replacement finish the batch without drawing the same picture twice?

### Prepare the orders

1. Choose an idea you can personalize, such as a storybook scene or holiday illustration for each child. You can reuse your Homework 1 idea.
2. Start with the [200-order CSV](../../../../examples/mediafactory/data/kids.csv). Keep each row’s ID and fill in the worker’s required text fields: `wish`, `greeting`, and `prompt`. Check the rows with `load_kids`. Use the same steps as lesson 3.1: `--step text --step illustration`. The text step saves the greeting and prompt in `card.json`; Sana reads the prompt and draws `illustration.png`. [Lesson 3.1](../../../../03-batch-media-generation-at-scale/01-batch-jobs.md)
3. Before launch, choose a budget, deadline and minimum judge pass rate for the illustrations. If a limit stops the run, report how far you got. [Run limits](../../../../03-batch-media-generation-at-scale/04-run-limits.md)

### Run, interrupt and resume

1. **Split the orders.** Eight groups of 25 is one option. With one available Spot GPU, run one group at a time. With two, you can run two at once. Apply the same limit to the replacement Job. Use a timeout and `--preemptible --follows-spot-price` on each Job. [Check available quota](../../../../03-batch-media-generation-at-scale/01-batch-jobs.md#quotas-set-how-many-jobs-run-at-once)
2. **Interrupt one group.** After a few pictures reach the bucket, cancel that Job and wait for it to stop. Save the IDs of the orders in that group with a complete, readable PNG. For example, if the first five pictures in a group of 25 are complete, give the replacement Job only the other 20 IDs.
3. **Prove what happened.** Read the order IDs the replacement worker actually drew from its illustration timings. Compare them with your saved list. Count every ID on both lists as a redraw. Like lesson 3.2, check that the original pictures still have the same file fingerprints after recovery. [Interrupt and resume](../../../../03-batch-media-generation-at-scale/02-spot-and-interruption.md)
4. **Read the results.** Use [`review_picture` in `batch_costs.py`](../../../../03-batch-media-generation-at-scale/code/batch_costs.py) to review one saved picture. Count saved pictures and judge passes separately. Measure elapsed time from the first submission through the final outcome, including waits. Add GPU costs for every illustration attempt, including the interrupted Job and its replacement, plus the picture review fees. [Cost example](../../../../03-batch-media-generation-at-scale/03-optimizing-cost.md)

### Judge a picture against your own brief

Suppose your storybook prompt asks for a child using their gift. A visible child is part of the order. Pass your checklist as `brief` to replace the Christmas checklist used in the lessons.

In your batch notebook, use the `batch` from submission, the `group_name` you passed to `batch.submit`, the returned `job_id`, and the matching CSV row as `order`. Create the judge once and reuse it across orders.

```python
from batch_costs import review_picture
from module2 import live_judge

judge = live_judge()
brief = (
    f"Storybook scene: {order['prompt']}\n"
    f"Must show: a child using this gift: {order['wishlist']}.\n"
    "Must not show: lettering or logos."
)
review = await review_picture(batch, group_name, job_id, order, judge, brief=brief)
print(order["id"], review["verdict"])
```

### Summary.json template

Keep one `summary.json` for the whole run. Replace the placeholders with your results. For `completed_records`, count distinct orders with a complete PNG. For `accepted_illustrations`, count those that passed the judge. Record order IDs in the two interruption lists. If a limit stopped the run, put the reason in `outcome`.

```json
{
  "records": 200,
  "completed_records": null,
  "outcome": "",
  "job_ids": [],
  "peak_parallel_jobs": null,
  "actual_wall_min": null,
  "total_cost_usd": null,
  "accepted_illustrations": null,
  "reviewed_illustrations": null,
  "completed_before_interruption": [],
  "generated_on_resume": [],
  "regenerated_count": null
}
```

### Question 1

How many minutes elapsed from the first Job submission to the end of your run?

### Question 2

What was the highest number of Spot Jobs running at the same time? Enter 1 if you ran them one at a time.

### Question 3

What was the estimated cost of the illustration run, including recovery and reviews, in USD?

### Question 4

How many previously saved pictures did the replacement Job draw again? Enter 0 if it skipped them all.

### Optional: add voice or video

After saving your illustration summary, you can try either extension on as many or as few orders as you like. Use `--step greeting` to turn a saved greeting into speech, or `--step clip` to animate a saved illustration. Point the worker at the order’s original output folder. The four homework answers cover the illustration run only. [Module 1 worker and disk settings](../../../../01-consistent-media-generation-on-serverless-gpus/04-serving-vs-batch.md)

## Learning in Public

Share your run in a short post. Tag DataTalksClub and Nebius, and submit the post link with your homework. Don't share credentials, Endpoint tokens or bucket keys.

See the [learning in public guide](https://datatalks.club/docs/courses/zoomcamp-logistics/learning-in-public/) for more ideas.

### Example post for LinkedIn

```text
Completed Module 3 of Production AI Agents for Generative Media!

I generated <N> personalized illustrations on Nebius Serverless AI, with <peak Jobs> Spot Jobs running at once.
The run took <minutes> minutes and cost about $<total>, including recovery.
I interrupted one Job. Its replacement drew <N> missing pictures and redrew <Z> previously saved pictures.

My code: <LINK>

@DataTalksClub @Nebius
```

## Submit the results

* Submit your results and your `summary.json` here: https://datatalks.club/courses/production-ai-agents-generative-media/2026/homework/module3
* All questions are about your own run. Any honest answer counts.

## Clean up

Cancel any Jobs still running after a stop or failure. Stop any Endpoints you used and delete any DevLabs you created for this homework once you have saved your work. Keep the evidence for your submission, remove temporary storage you no longer need, and check **Billing → Usage** the next day.
