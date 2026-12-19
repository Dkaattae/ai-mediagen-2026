"""Homework 3: 200 try-on pictures on Spot Jobs, one interruption and resume, judged, priced.

Built on the lesson code in ../code (3.1 submit, 3.2 pause/cancel/resume, 3.3 judge, 3.4 limits).
The flow, one group at a time (or `parallel` groups at a time after the interruption):

    g01: pausing worker draws `pause_after` pictures and waits -> cancel -> fingerprint them
    g01-resume: a new Job gets only the missing g01 orders
    g02 ... gNN: the regular course worker, --step text --step illustration
    after every Job: judge its new pictures, then check budget, deadline and pass rate

Every step can be rerun with the same run_id: Jobs are reused from their local receipts,
the saved fingerprints are reused, and judge verdicts are cached per picture.
"""

import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))

from batch_costs import review_picture  # noqa: E402
from batch_jobs import Order, SpotBatch, read_rows, wait_for_jobs  # noqa: E402
from module2 import LLMPrice  # noqa: E402
from spot_resume import (  # noqa: E402
    cancel_and_wait,
    drawn_order_ids,
    fingerprints,
    first_snapshot,
    finished_time,
    job_info,
    save_json,
    submit_pausing_worker,
    wait_for_pictures,
)

HERE = Path(__file__).resolve().parent
ORDERS_CSV = HERE / "hw3-orders.csv"
SCENE_TEXT = {
    "city": "a busy city street, morning light",
    "beach": "a sunny beach by the sea",
    "studio": "a photo studio with a plain light grey backdrop",
}
VIEW_TEXT = {
    "front": "the person faces the camera",
    "side": "the person is in side profile",
    "back": "the person is seen from behind, facing away",
}
GOOD = {"PASS", "RETRY", "WEAK", "UNPARSEABLE"}  # a saved, readable PNG that reached the judge


class Limits(BaseModel):
    """Chosen before launch. A breach stops new Jobs; the summary says how far the run got."""

    budget_usd: float
    deadline_minutes: float
    min_acceptance: float
    # Used only to estimate the next Job's cost before submitting it.
    startup_minutes_estimate: float = 8.0
    seconds_per_picture_estimate: float = 2.0
    judge_usd_per_picture_estimate: float = 0.001


def load_orders(path: Path = ORDERS_CSV) -> list[Order]:
    orders = read_rows(path)
    ids = [o["id"] for o in orders]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate order IDs")
    return orders


def split(orders: list[Order], size: int) -> dict[str, list[Order]]:
    """g01, g02, ... with at most `size` orders each, in CSV order."""
    return {
        f"g{n:02d}": orders[start : start + size]
        for n, start in enumerate(range(0, len(orders), size), start=1)
    }


def brief(order: Order) -> str:
    """The judge's checklist for one try-on picture (replaces the lessons' Christmas brief)."""
    return (
        f"Fashion try-on photo. Order: {order['prompt']}\n"
        f"Must show: one adult person in the foreground wearing {order['outfit']}; "
        f"{VIEW_TEXT[order['view']]}; the setting is {SCENE_TEXT[order['scene']]}. "
        "Blurred passers-by in the background are fine.\n"
        "Must not show: lettering, logos, watermarks, a second person in the foreground, "
        "or a different garment in place of one that was ordered."
    )


def estimate_job_usd(limits: Limits, pictures: int, spot_rate: float) -> float:
    minutes = limits.startup_minutes_estimate + pictures * limits.seconds_per_picture_estimate / 60
    return minutes / 60 * spot_rate + pictures * limits.judge_usd_per_picture_estimate


class Run:
    """One homework run: Job receipts, timings, reviews and the stop reason."""

    def __init__(
        self,
        batch: SpotBatch,
        orders: list[Order],
        group_size: int,
        limits: Limits,
        spot_rate: float,
        judge_price: LLMPrice,
        judge: Any,
        *,
        pause_after: int = 5,
        parallel: int = 1,
    ) -> None:
        self.batch = batch
        self.orders = orders
        self.groups = split(orders, group_size)
        self.limits = limits
        self.spot_rate = spot_rate
        self.judge_price = judge_price
        self.judge = judge
        self.pause_after = pause_after
        self.parallel = parallel
        self.jobs: dict[str, str] = {}  # label -> job ID
        self.job_orders: dict[str, list[Order]] = {}  # label -> orders it was given
        self.reviews: dict[str, dict[str, Any]] = {}  # order ID -> review of its saved PNG
        self.before: dict[str, dict[str, str]] = {}
        self.drawn_on_resume: set[str] = set()
        self.stop_reason: str | None = None

    # ---- money and time --------------------------------------------------------------------

    def job_window(self, label: str) -> tuple[datetime, datetime]:
        job = job_info(self.jobs[label])
        created = datetime.fromisoformat(job["metadata"]["created_at"])
        fallback = "before-resume.json" if label == "g01" else None
        try:
            finished = finished_time(self.batch, label, job, fallback_key=fallback)
        except ValueError:
            # A failed Job with no end time: count it as running until now (an upper bound).
            finished = datetime.now(UTC)
        return created, finished

    def gpu_usd(self) -> float:
        seconds = 0.0
        for label in self.jobs:
            created, finished = self.job_window(label)
            seconds += (finished - created).total_seconds()
        return seconds / 3600 * self.spot_rate

    def judge_usd(self) -> float:
        tokens_in = sum(r.get("tokens_in", 0) for r in self.reviews.values())
        tokens_out = sum(r.get("tokens_out", 0) for r in self.reviews.values())
        return self.judge_price.cost(tokens_in, tokens_out)

    def first_submit(self) -> datetime:
        return min(self.job_window(label)[0] for label in self.jobs)

    def peak_parallel(self) -> int:
        events = []
        for label in self.jobs:
            start, end = self.job_window(label)
            events += [(start, 1), (end, -1)]
        running = peak = 0
        for _, step in sorted(events, key=lambda e: (e[0], e[1])):
            running += step
            peak = max(peak, running)
        return peak

    def pass_rate(self) -> float | None:
        judged = [r for r in self.reviews.values() if r["verdict"] in GOOD]
        if not judged:
            return None
        return sum(r["verdict"] == "PASS" for r in judged) / len(judged)

    # ---- limits ----------------------------------------------------------------------------

    def check_plan(self) -> None:
        """Refuse to start if the whole plan can't fit the budget even by estimate."""
        jobs = len(self.groups) + 1  # +1 for the resume Job
        estimate = sum(estimate_job_usd(self.limits, len(g), self.spot_rate) for g in self.groups.values())
        estimate += self.limits.startup_minutes_estimate / 60 * self.spot_rate  # the resume Job's startup
        print(f"Plan: {len(self.orders)} orders, {jobs} Jobs, estimated ${estimate:.2f}")
        if estimate > self.limits.budget_usd:
            raise ValueError(
                f"Estimated ${estimate:.2f} is over the ${self.limits.budget_usd:.2f} budget. "
                "Raise the budget or use bigger groups (fewer startups)."
            )

    def may_submit(self, pictures: int) -> bool:
        """Before each new Job: budget, deadline and pass-rate checks. Sets stop_reason."""
        if self.jobs:
            spent = self.gpu_usd() + self.judge_usd()
            next_cost = estimate_job_usd(self.limits, pictures, self.spot_rate)
            if spent + next_cost > self.limits.budget_usd:
                self.stop_reason = f"budget_limit: spent ${spent:.2f}, next Job ~${next_cost:.2f}"
                return False
            minutes = (datetime.now(UTC) - self.first_submit()).total_seconds() / 60
            if minutes > self.limits.deadline_minutes:
                self.stop_reason = f"deadline: {minutes:.0f} min elapsed"
                return False
            rate = self.pass_rate()
            if rate is not None and rate < self.limits.min_acceptance:
                self.stop_reason = f"acceptance_rate_below_minimum: {rate:.0%}"
                return False
        return True

    # ---- the steps -------------------------------------------------------------------------

    async def review(self, label: str, orders: list[Order]) -> None:
        """Judge each saved PNG this Job made. Missing pictures cost nothing and stay MISSING."""
        for order in orders:
            result = await review_picture(
                self.batch, label, self.jobs[label], order, self.judge, brief=brief(order)
            )
            if result["verdict"] != "MISSING" or order["id"] not in self.reviews:
                self.reviews[order["id"]] = result
        verdicts = [self.reviews[o["id"]]["verdict"] for o in orders if o["id"] in self.reviews]
        print(f"{label}: {verdicts.count('PASS')} PASS of {sum(v in GOOD for v in verdicts)} judged")

    async def interrupted_group(self) -> None:
        """g01: draw a few, cancel, then give only the missing orders to a replacement Job."""
        label, orders = "g01", self.groups["g01"]
        self.jobs[label] = submit_pausing_worker(self.batch, label, orders, self.pause_after)
        self.job_orders[label] = orders
        wait_for_pictures(self.batch, self.jobs[label], label, self.pause_after)
        cancel_and_wait(self.jobs[label], label)
        self.before = first_snapshot(self.batch, label)
        print(f"Saved before the interruption: {sorted(self.before)}")
        await self.review(label, [o for o in orders if o["id"] in self.before])

        remaining = [o for o in orders if o["id"] not in self.before]
        resume = f"{label}-resume"
        if not self.may_submit(len(remaining)):
            return
        self.jobs[resume] = self.batch.submit(resume, remaining)
        self.job_orders[resume] = remaining
        state = wait_for_jobs({resume: self.jobs[resume]})[resume]
        if state != "COMPLETED":
            print(f"{resume} ended {state}; its saved pictures still count.")
        else:
            self.drawn_on_resume = drawn_order_ids(self.batch, resume)
        if fingerprints(self.batch, label) != self.before:
            raise RuntimeError("The pictures saved before the interruption changed.")
        await self.review(resume, remaining)

    async def other_groups(self) -> None:
        labels = [label for label in self.groups if label != "g01"]
        for start in range(0, len(labels), self.parallel):
            wave = labels[start : start + self.parallel]
            pictures = sum(len(self.groups[label]) for label in wave)
            if not self.may_submit(pictures):
                return
            for label in wave:
                self.jobs[label] = self.batch.submit(label, self.groups[label])
                self.job_orders[label] = self.groups[label]
            states = wait_for_jobs({label: self.jobs[label] for label in wave})
            for label in wave:
                if states[label] != "COMPLETED":
                    print(f"{label} ended {states[label]}; check its logs.")
                await self.review(label, self.groups[label])

    async def run(self) -> dict[str, Any]:
        self.check_plan()
        await self.interrupted_group()
        if self.stop_reason is None:
            await self.other_groups()
        return self.summary()

    # ---- the report ------------------------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        """The Homework 3 summary.json template, plus the numbers behind it."""
        completed = sorted(i for i, r in self.reviews.items() if r["verdict"] in GOOD)
        accepted = sorted(i for i, r in self.reviews.items() if r["verdict"] == "PASS")
        regenerated = sorted(self.drawn_on_resume & set(self.before))
        gpu, judge = self.gpu_usd(), self.judge_usd()
        wall = (datetime.now(UTC) - self.first_submit()).total_seconds() / 60
        outcome = self.stop_reason or (
            "completed" if len(completed) == len(self.orders) else
            f"finished with {len(self.orders) - len(completed)} orders missing a picture"
        )
        report = {
            "records": len(self.orders),
            "completed_records": len(completed),
            "outcome": outcome,
            "job_ids": list(self.jobs.values()),
            "peak_parallel_jobs": self.peak_parallel(),
            "actual_wall_min": round(wall, 1),
            "total_cost_usd": round(gpu + judge, 4),
            "accepted_illustrations": len(accepted),
            "reviewed_illustrations": len(completed),
            "completed_before_interruption": sorted(self.before),
            "generated_on_resume": sorted(self.drawn_on_resume),
            "regenerated_count": len(regenerated),
            # Extra detail, not in the course template.
            "details": {
                "run_id": self.batch.run_id,
                "jobs": self.jobs,
                "gpu_usd": round(gpu, 4),
                "judge_usd": round(judge, 4),
                "spot_usd_per_hour": self.spot_rate,
                "judge_price": self.judge_price.model_dump(),
                "pass_rate": self.pass_rate(),
                "usd_per_accepted": round((gpu + judge) / len(accepted), 4) if accepted else None,
                "limits": self.limits.model_dump(),
                "regenerated_ids": regenerated,
                "verdicts": {i: r["verdict"] for i, r in sorted(self.reviews.items())},
                "missing": sorted({o["id"] for o in self.orders} - set(completed)),
            },
        }
        save_json(self.batch, "summary.json", report)
        (HERE / "summary.json").write_text(json.dumps(report, indent=2))
        return report
