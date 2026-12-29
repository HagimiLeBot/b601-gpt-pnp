"""Recompute first-chunk side counts from the archived appearance experiment."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

DATA = Path(__file__).resolve().parents[1] / "data"
VIEWS = ("raw", "hidden", "normalized")
CUES = {"act": ("none",), "smol": ("blue", "orange")}


def recompute(folder=DATA):
    archive = json.loads((folder / "appearance.json").read_text(encoding="utf-8"))
    direction = json.loads((folder / "direction.json").read_text(encoding="utf-8"))
    scores = aligned = flips = pairs = 0
    conditions = {}
    for policy, cues in CUES.items():
        model = archive[policy]
        ref = direction[policy]["matched_starts"]
        seeds = [None] if policy == "act" else [1103, 2207, 3301, 4409, 5501, 6607]
        if not (model["policy"] == ref["policy"] == policy and model["checkpoint_verified"] is True
                and model["seed"] == ref["seed"] == seeds and len(model["rows"]) == 8):
            raise ValueError(f"Unexpected {policy} checkpoint, seeds or start count")
        rows = model["rows"]
        for i, (row, other) in enumerate(zip(rows, ref["rows"], strict=True), 1):
            if not (row["case"] == other["case"] == f"C{i:02}" and row["order"] == other["order"]
                    and sorted(row["order"]) == ["blue", "orange"]):
                raise ValueError(f"Wrong start or layout at {policy} C{i:02}")
            if row["normalized"][cues[0]] != other["orange"]:
                raise ValueError(f"Mismatch with direction.json at {policy} C{i:02}")
            aligned += len(other["orange"])

        conditions[policy] = {}
        for view in VIEWS:
            by_cue = conditions[policy][view] = {}
            for cue in cues:
                values, margins = [], []
                for row in rows:
                    draws = row[view][cue]
                    if (set(row[view]) != set(cues) or len(draws) != len(seeds)
                            or not all(type(x) in (int, float) and math.isfinite(x) for x in draws)):
                        raise ValueError(f"Invalid projections at {policy} {row['case']} {view} {cue}")
                    scores += len(draws)
                    p = mean(draws)  # Each start contributes once, regardless of seed count.
                    values.append(p)
                    margins.append(p - .5 if row["order"][1] == "orange" else .5 - p)
                by_cue[cue] = dict(starts=len(values), right=sum(p > .5 for p in values),
                                   orange=sum(m > 0 for m in margins), margin=round(mean(margins), 6),
                                   means=values)
            if policy == "smol":
                for a, b in zip(by_cue["blue"]["means"], by_cue["orange"]["means"], strict=True):
                    flips += min(a, b) < .5 < max(a, b)
                    pairs += 1
    return dict(scores=scores, direction_matches=aligned, conditions=conditions,
                smol_cue_crossings=flips, smol_cue_pairs=pairs)


def describe(result):
    lines = [f"{result['scores']} first-chunk scores. "
             f"{result['direction_matches']} shared scores match direction.json.",
             "Orange refers to the original orange site. Counts describe direction only.",
             "Policy   View         Cue      Right  Orange   Signed margin"]
    for policy, views in result["conditions"].items():
        name = "ACT" if policy == "act" else "SmolVLA"
        for view, cues in views.items():
            for cue, r in cues.items():
                n = r["starts"]
                lines.append(f"{name:8} {view:12} {cue:8} {r['right']}/{n}    "
                             f"{r['orange']}/{n}      {r['margin']:+.6f}")
    lines.append(f"SmolVLA cue changes crossing 0.5: "
                 f"{result['smol_cue_crossings']}/{result['smol_cue_pairs']}")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Include all per-start means")
    args = parser.parse_args()
    report = recompute()
    print(json.dumps(report, indent=2, allow_nan=False) if args.json else describe(report))
