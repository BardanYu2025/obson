"""One durable wall clock and one score-blind training target for the entire pair of seeds."""

import json
import math
import time
from pathlib import Path

from .common import DESIGN, ROOT, save_json, sha


DEFAULT_WORK = "/root/autodl-tmp/babel-price-autoencoder-96g"


class TimeBudgetExceeded(RuntimeError):
    pass


def bind_work(work, seal):
    owner = work / "experiment-owner.json"
    wanted = {"experiment": ROOT.name, "release": seal}
    if owner.exists():
        if json.loads(owner.read_text()) != wanted:
            raise ValueError("Work directory owned by another experiment or release")
        return
    reserved = {"cache", "qualification.json", "process.lock", "supervisor.lock"}
    if any(p.name not in reserved for p in work.iterdir()):
        raise ValueError(
            f"Refusing to adopt an existing unrelated work directory: {work}"
        )
    save_json(owner, wanted)


def open_clock(work, seal, started):
    path = work / "wall-clock.json"
    if path.exists():
        clock = json.loads(path.read_text())
        if clock["release"] != seal or not math.isclose(
            clock["deadline_unix"] - clock["start_unix"],
            DESIGN["wall_seconds"],
            abs_tol=0.01,
        ):
            raise ValueError(
                "Clock does not belong to this release and 24-hour session"
            )
        return clock
    if (
        (work / "preflight.json").exists()
        or (work / "plan.json").exists()
        or any(work.glob("seed-*/latest.json"))
    ):
        raise ValueError("Existing runs need their original wall clock")
    clock = {
        "release": seal,
        "start_unix": started,
        "deadline_unix": started + DESIGN["wall_seconds"],
    }
    save_json(path, clock)
    return clock


def training_steps(identity):
    steps = identity["training_steps"]
    if steps not in DESIGN["step_tiers"]:
        raise ValueError("Checkpoint target is outside the sealed step tiers")
    return steps


def choose_plan(card, deadline, now):
    rate = DESIGN["train_rate_margin"] * card["p90_seconds"]
    # The measured checkpoint cost includes the model, AdamW and its disk digest.
    checkpoint_seconds = max(3.0, 1.5 * card["checkpoint_write_hash_seconds"])
    available = deadline - now
    estimates = {}
    for steps in DESIGN["step_tiers"]:
        n = len(DESIGN["seeds"])
        expected = n * (
            steps * rate
            + math.ceil(steps / DESIGN["checkpoint_every"]) * checkpoint_seconds
        )
        estimates[str(steps)] = (
            expected + DESIGN["probe_steps"] * rate + DESIGN["close_reserve_seconds"]
        )
    selected = next(
        (s for s in DESIGN["step_tiers"] if estimates[str(s)] <= available), None
    )
    return {
        "training_steps": selected,
        "planned_unix": now,
        "deadline_unix": deadline,
        "remaining_at_selection_seconds": available,
        "micro_pairs": card["micro_pairs"],
        "guarded_seconds_per_update": rate,
        "guarded_seconds_per_checkpoint": checkpoint_seconds,
        "reserve_eval_and_export_seconds": DESIGN["close_reserve_seconds"],
        "two_seed_seconds_by_tier_including_reserve": estimates,
    }


def check_remaining_pair(work, plan):
    # A separated preflight, a shutdown, or an interrupted run spends the same clock.
    # Keep the registered horizon. Do not launch hours of work if the pair cannot fit.
    target = plan["training_steps"]
    remaining = 0
    checkpoints = 0
    stages = 0
    for seed in DESIGN["seeds"]:
        folder = work / f"seed-{seed}"
        pointer = folder / "latest.json"
        step = json.loads(pointer.read_text())["step"] if pointer.is_file() else 0
        if step < 0 or step > target or step % DESIGN["checkpoint_every"]:
            raise ValueError("Checkpoint is outside its selected budget")
        remaining += target - step
        checkpoints += math.ceil((target - step) / DESIGN["checkpoint_every"])
        stages += not (work / "download" / f"seed-{seed}.tar.gz.json").is_file()
    if not remaining:
        return
    if not (work / "fit-control.json").is_file():
        remaining += DESIGN["probe_steps"]
    needed = (
        remaining * plan["guarded_seconds_per_update"]
        + checkpoints * plan["guarded_seconds_per_checkpoint"]
        + max(0.5, stages / len(DESIGN["seeds"]))
        * plan["reserve_eval_and_export_seconds"]
    )
    if time.time() + needed > plan["deadline_unix"] + 1:
        raise TimeBudgetExceeded(
            "Remaining time no longer covers both locked targets and stage outputs"
        )


def check_next_block(plan, count):
    if plan is None:
        return
    # Leave finalization time; never change a per-seed target after seeing any training result.
    cost = (
        count * plan["guarded_seconds_per_update"]
        + plan["guarded_seconds_per_checkpoint"]
    )
    if (
        time.time() + cost + plan["reserve_eval_and_export_seconds"] / 2
        >= plan["deadline_unix"]
    ):
        raise TimeBudgetExceeded(
            "Time for another checkpoint interval is insufficient; last committed weights retained"
        )


def budget_stop(work, reason):
    pointers = {
        p.parent.name: json.loads(p.read_text())
        for p in sorted(Path(work).glob("seed-*/latest.json"))
    }
    directory = Path(work) / "download"
    completed = {}
    for name, decision in (
        ("development", "development-decision.json"),
        ("final", "confirmation.json"),
    ):
        receipt = directory / (name + "-review.tar.gz.json")
        path = directory / decision
        if receipt.is_file() and path.is_file():
            digest = sha(path)
            if (
                json.loads(receipt.read_text()).get("members", {}).get("decision.json")
                == digest
            ):
                completed[name] = {"decision": decision, "sha256": digest}
    save_json(
        directory / "time-budget-stop.json",
        {
            "status": "incomplete_time_budget",
            "reason": str(reason),
            "latest_checkpoints": pointers,
            "completed_scientific_stages": completed,
            "recorded_unix": time.time(),
        },
    )


def lock_plan(work, card, identity):
    clock = json.loads((work / "wall-clock.json").read_text())
    if clock["release"] != identity["release"]:
        raise ValueError("Mismatched time budget and code")
    path = work / "plan.json"
    binding = {
        "identity": identity,
        "clock_sha256": sha(work / "wall-clock.json"),
        "preflight_sha256": sha(work / "preflight.json"),
    }
    if path.exists():
        prior = json.loads(path.read_text())
        expected = {
            **choose_plan(card, clock["deadline_unix"], prior["planned_unix"]),
            **binding,
        }
        if prior != expected:
            raise ValueError("Immutable budget or benchmark changed before resume")
        return prior
    plan = {**choose_plan(card, clock["deadline_unix"], time.time()), **binding}
    save_json(path, plan)
    return plan
