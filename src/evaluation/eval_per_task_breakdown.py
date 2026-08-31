"""WOLF README Section 8.5 - Per-Task Breakdown.

Aggregates 8.2-8.4 results across all four tasks without pooling them into one
number - FetchReach (no contact) is expected easiest; FetchPush/Slide/PickAndPlace
(has_object=True, contact-rich) progressively harder.
"""

from __future__ import annotations

from src.envs.nominal_env import FETCH_TASK_IDS, HAS_OBJECT


def aggregate_per_task_report(results_by_task: dict[str, dict]) -> dict:
    """`results_by_task` keyed by task name (see `FETCH_TASK_IDS`); returns a report
    table, not a single pooled score."""
    missing = set(FETCH_TASK_IDS) - set(results_by_task)
    if missing:
        raise ValueError(f"missing results for tasks: {sorted(missing)}")

    rows = []
    for task in FETCH_TASK_IDS:
        row = {"task": task, "has_object": HAS_OBJECT[task], **results_by_task[task]}
        rows.append(row)

    # Sanity-check the expected difficulty ordering (README Section 7/8.5) - a
    # violation is worth flagging, not silently discarding.
    no_object_rows = [r for r in rows if not r["has_object"]]
    object_rows = [r for r in rows if r["has_object"]]
    ordering_note = None
    if no_object_rows and object_rows and "pid_guided_success_rate" in rows[0]:
        easiest = no_object_rows[0]["pid_guided_success_rate"]
        hardest_avg = sum(r["pid_guided_success_rate"] for r in object_rows) / len(object_rows)
        if easiest < hardest_avg:
            ordering_note = (
                "FetchReach scored lower than the has_object average - contrary to "
                "the expected difficulty ordering (README Section 7); worth "
                "investigating rather than assuming the ordering just holds."
            )

    return {"rows": rows, "ordering_note": ordering_note}
