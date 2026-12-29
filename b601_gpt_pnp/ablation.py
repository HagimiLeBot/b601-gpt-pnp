"""Score recorded language choices and first-chunk projections without a GPU."""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

from .planner import LOWER_ROW_PROMPT, PROMPT

ROOT = Path(__file__).resolve().parent.parent


def check(ok, message):
    if not ok:
        raise ValueError(message)


def replay(root=ROOT):
    def load(name):
        return json.loads((root / "data" / name).read_text(encoding="utf-8"))

    cases = load("cases.json")
    messages = load("astra.json")["rows"]
    models = load("direction.json")
    check(len(cases) == 8 and len(messages) == 16, "Expected two eight-request runs")
    report = {"selection": {}, "policy": {}}
    for version, prompt in (("v1", PROMPT), ("v2", LOWER_ROW_PROMPT)):
        rows = [x for x in messages if x["prompt"] == version]
        check(len(rows) == 8, "Missing prompt observations")
        correct = 0
        for i, (row, case) in enumerate(zip(rows, cases, strict=True), 1):
            check(row["model_requested"] == "gpt-6.3-astra", "Unexpected requested model")
            check(row["prompt_sha256"] == hashlib.sha256(prompt.encode()).hexdigest(), "Changed prompt")
            check(row["id"] == f"C{i:02}" and row["order"] == case["colors"]
                  and row["instruction"] == case["instruction"], "Stimulus mismatch")
            correct += row["decision"] == "pick_" + case["target"]
        report["selection"][version] = dict(correct=correct, n=len(rows),
            median_ms=round(statistics.median(x["latency_ms"] for x in rows), 2))

    for model in ("act", "smol"):
        dataset = models[model]
        starts = dataset["matched_starts"]
        count = 1 if model == "act" else 6
        check(starts["policy"] == model and len(starts["seed"]) == count, "Wrong policy or seed count")
        pairs = []
        for i, (row, case) in enumerate(zip(starts["rows"], cases, strict=True), 1):
            image = root / "examples" / "frames" / f"C{i:02}.png"
            check(hashlib.sha256(image.read_bytes()).hexdigest() == row["sha256"], "Changed start")
            check(row["case"] == f"C{i:02}" and row["order"] == case["colors"], "Wrong order")
            left, right = row["order"]
            check(all(len(row[c]) == count and all(map(math.isfinite, row[c]))
                      for c in (left, right)), "Invalid projection")
            l, r = [statistics.mean(row[c]) for c in (left, right)]
            decision = next(x["decision"] for x in messages if x["id"] == row["case"] and x["prompt"] == "v2")
            chosen = {f"pick_{left}": l, f"pick_{right}": r}.get(decision)
            target_side = "left" if case["target"] == left else "right"
            matched = chosen is not None and (chosen < .5 if target_side == "left" else chosen > .5)
            pairs.append(dict(case=row["case"], left=l, right=r, v2_chosen=chosen,
                              target_side=target_side, v2_target_side_match=matched))
        other = dataset["historical_pairs"]
        check(len({x["key"] for x in other}) == len(other) == 35, "Invalid historical set")
        report["policy"][model] = dict(
            starts=len(pairs), rightward=sum(x["right"] > x["left"] for x in pairs),
            straddled=sum(x["left"] < .5 < x["right"] for x in pairs),
            v2_target_side_match=sum(x["v2_target_side_match"] for x in pairs),
            historical_straddled=sum(statistics.mean(x["left"]) < .5 < statistics.mean(x["right"]) for x in other),
            historical_total=len(other), pairs=pairs)
    return report


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, allow_nan=False))
