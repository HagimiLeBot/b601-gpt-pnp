"""Recompute the two-cube study from public records, without a robot or network."""
from __future__ import annotations

from hashlib import sha256
import json
import math
import re
from pathlib import Path
from statistics import median

from . import planner, rule_baseline

DATA = Path(__file__).resolve().parent.parent / "data"
COLORS = ("blue", "orange")
POLICIES = ("ACT", "SmolVLA")
IDS = tuple(f"C{i:02d}" for i in range(1, 9))
MODEL = "gpt-6.1-terra"

SCOPE = "one_selected_final_record_per_policy_and_layout"
BATCHES = {"act": ("ACT", 60000), "smol": ("SmolVLA", 20000)}
PROMPTS = {"general": planner.PROMPT, "lower_row": planner.LOWER_ROW_PROMPT}


def _require(ok: bool, message: str) -> None:
    # Keep these checks active when Python runs with -O.
    if not ok:
        raise ValueError(message)


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(value: str) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{64}", value))


def _check_recording(key, row, chunks, policy, target):
    size = 100 if policy == "ACT" else 50
    n = row["frames"]
    _require(row["actions"] == n > 0 and row["entered_policy"] is True, f"{key}: action count")
    _require(row["arm_home_verified"] and row["driver_disconnected"], f"{key}: teardown")
    _require(row["chunk_size"] == size and len(chunks) == row["chunks"], f"{key}: chunk count")
    _require([c["frame"] for c in chunks] == list(range(0, n, size)), f"{key}: chunk times")
    _require(chunks[0]["mode"] == "guided" and
             sum(c["mode"] == "guided" for c in chunks) == row["guided_chunks"],
             f"{key}: guidance count")
    for c in chunks:
        label = f"{key} frame {c['frame']}"
        edited = c["mode"] == "guided"
        _require(c["mode"] in ("guided", "raw") and (c["changed_px"] > 0) == edited and
                 c["changed_px"] >= 0, f"{label}: input mode")
        _require(_digest(c["source_sha256"]) and _digest(c["policy_sha256"]) and
                 (c["source_sha256"] != c["policy_sha256"]) == edited, f"{label}: input hashes")
        _require(not c["normalized"] or (edited and target == "orange"), f"{label}: recoloring")
        token = 4461 if target == "blue" or c["normalized"] else 10245
        _require(c["token"] == (token if policy == "SmolVLA" else None), f"{label}: color token")

    gate = row["transfer"]
    after = row["after_home"]
    if row["manual_stop"]:
        _require(gate["reason"] == "no_confirmed_transfer" and gate["clear_stop"] is None
                 and after is None, f"{key}: manual stop")
        return
    _require(gate["held_color"] in COLORS and
             0 <= gate["held"] <= gate["opening"] < gate["clear_stop"] == n and
             row["cancelled_actions"] == (-n) % size, f"{key}: stop timing")
    expected = "released_target" if gate["held_color"] == target else "released_other"
    _require(gate["reason"] == expected, f"{key}: release color")
    _require(after and after["color"] == target and after["frames"] >= 61 and
             after["seconds"] >= 2 and after["landing"] in ("inside", "outside", "uncertain"),
             f"{key}: post-return evidence")
    if after["landing"] == "inside":
        _require(after["max_drift_px"] <= 2.5 and after["min_margin_px"] > 3, f"{key}: box margin")


def _validate(cases, guided, chunks, reviews, v5):
    _require([c["ordinal"] for c in cases] == list(range(1, 9)), "case order")
    lookup = dict(zip(IDS, cases, strict=True))
    for cid, case in lookup.items():
        _require(sorted(case["colors"]) == list(COLORS) and case["target"] in COLORS,
                 f"{cid}: colors")
    batches = guided["batches"]
    _require(guided["scope"] == reviews["scope"] == SCOPE, "layout scoring scope")
    _require(reviews["source"] == "operator_confirmed" and
             reviews["metric"] == "successful_pick_and_place", "review metadata")
    _require([b["id"] for b in batches] == list(BATCHES), "policy membership")
    expected = [(p, cid) for p in POLICIES for cid in IDS]
    _require([(r["policy"], r["case_id"]) for r in reviews["rows"]] == expected, "review order")
    verdicts = dict(zip(expected, reviews["rows"], strict=True))
    used_chunks, source_ids = set(), set()
    for b in batches:
        bid = b["id"]
        policy, step = BATCHES[bid]
        _require((b["policy"], b["checkpoint_step"]) == (policy, step), f"{bid}: checkpoint")
        _require(_digest(b["rules_sha256"]) and b["rules_sha256"] == batches[0]["rules_sha256"],
                 f"{bid}: rule digest")
        _require(tuple(r["case_id"] for r in b["rows"]) == IDS, f"{bid}: trial order")
        for row in b["rows"]:
            cid = row["case_id"]
            case = lookup[cid]
            key = f"{bid}/{cid}"
            _require(row["instruction"] == case["instruction"] and
                     row["observed_colors"] == case["colors"], f"{key}: planner input")
            _require(row["gpt_model"] == MODEL and _digest(row["source_sha256"]) and
                     _digest(row["status_sha256"]) and row["source_sha256"] not in source_ids,
                     f"{key}: provenance")
            source_ids.add(row["source_sha256"])
            prompt = "lower_row" if policy == "SmolVLA" or cid == "C05" else "general"
            _require(row["prompt"] == prompt and
                     row["prompt_sha256"] == sha256(PROMPTS[prompt].encode()).hexdigest(),
                     f"{key}: prompt identity")
            for method in ("rule", "gpt"):
                delay = row[method + "_latency_ms"]
                _require(math.isfinite(delay) and delay >= 0 and
                         row[method + "_decision"] in ("pick_blue", "pick_orange", "clarify"),
                         f"{key}: {method} decision")
            rule = rule_baseline.decide(row["instruction"],
                                        {"order": row["observed_colors"], "uncertain": False})
            _require(row["rule_decision"] == rule, f"{key}: rule mismatch")
            _require(row["outcome"] == "recorded" and
                     row["gpt_decision"] == "pick_" + case["target"], f"{key}: dispatch")
            verdict = verdicts[(policy, cid)]
            _require(verdict["source_sha256"] == row["source_sha256"] and
                     verdict["target"] == case["target"], f"{key}: review source")
            _require(row["review"] in ("failure", "success") and
                     row["review"] == verdict["review"], f"{key}: review conflict")
            _require(key in chunks, f"{key}: missing chunks")
            _check_recording(key, row, chunks[key], policy, case["target"])
            used_chunks.add(key)
    _require(set(chunks) == used_chunks, "unexpected chunk records")

    _require(len(v5) == 16 and {(r["policy"], r["case_id"]) for r in v5} ==
             {(p, cid) for p in POLICIES for cid in IDS}, "V5 membership")
    for r in v5:
        case = lookup[r["case_id"]]
        _require([r["left"], r["right"]] == case["colors"] and r["target"] == case["target"],
                 "V5 layout mismatch")
        _require(r["first_choice"] in (*COLORS, "unclear") and type(r["placed"]) is bool,
                 "V5 label")
        _require(r["visibility_exception"] == (r["policy"] == "SmolVLA" and r["case_id"] == "C08"),
                 "V5 visibility exception")
    return lookup


def _score(rows, lookup):
    def ids(items):
        return [r["case_id"] for r in items]

    def correct(name):
        return sum(r[name + "_decision"] == "pick_" + lookup[r["case_id"]]["target"] for r in rows)

    def tally(group):
        return {"placed": sum(r["review"] == "success" for r in group), "layouts": len(group)}

    totals = tally(rows)
    return {
        **totals,
        "placement_pct": round(100 * totals["placed"] / totals["layouts"], 2),
        "gpt_correct": correct("gpt"),
        "rule_correct": correct("rule"),
        "median_gpt_ms": round(median(r["gpt_latency_ms"] for r in rows), 3),
        "recorded_frames": sum(r["frames"] for r in rows),
        "prediction_chunks": sum(r["chunks"] for r in rows),
        "operator_success_ids": ids(r for r in rows if r["review"] == "success"),
        "operator_failure_ids": ids(r for r in rows if r["review"] == "failure"),
        "release_target_ids": ids(r for r in rows if r["transfer"]["reason"] == "released_target"),
        "release_other_ids": ids(r for r in rows if r["transfer"]["reason"] == "released_other"),
        "no_transfer_ids": ids(r for r in rows if r["transfer"]["reason"] == "no_confirmed_transfer"),
        "stable_inside_ids": ids(r for r in rows if (r["after_home"] or {}).get("landing") == "inside"),
        "by_target": {c: tally([r for r in rows if lookup[r["case_id"]]["target"] == c]) for c in COLORS},
    }


def recompute(folder: Path = DATA) -> dict:
    """Recompute one selected outcome per policy and layout ID."""
    cases = _read(folder / "cases.json")
    guided = _read(folder / "guided.json")
    chunks = _read(folder / "chunks.json")
    reviews = _read(folder / "operator_review.json")
    v5 = _read(folder / "v5.json")["rows"]
    lookup = _validate(cases, guided, chunks, reviews, v5)
    summaries = {b["id"]: _score(b["rows"], lookup) for b in guided["batches"]}

    reference = {}
    for policy in POLICIES:
        group = [r for r in v5 if r["policy"] == policy]
        reference[policy] = {
            "trials": len(group),
            "first_choice_correct": sum(r["first_choice"] == r["target"] for r in group),
            "first_choice_unclear": sum(r["first_choice"] == "unclear" for r in group),
            "placed": sum(r["placed"] for r in group),
            "placed_ids": [r["case_id"] for r in group if r["placed"]],
            "by_target": {color: {"trials": sum(r["target"] == color for r in group),
                                  "placed": sum(r["target"] == color and r["placed"] for r in group)}
                          for color in COLORS},
        }
    return {
        "scope": SCOPE,
        "selector": MODEL,
        "batches": summaries,
        "v5": reference,
    }


def verify(folder: Path = DATA) -> dict:
    """Fail if the recomputed result differs from the published snapshot."""
    report = recompute(folder)
    _require(report == _read(folder / "summary.json"), "data/summary.json differs from the layout records")
    return report


def describe(report: dict) -> str:
    """Print placement and selector scores for the same selected layout records."""
    lines = ["Final placement by layout | one selected execution per policy and ID"]
    for bid, (policy, _) in BATCHES.items():
        values = report["batches"][bid]
        colors = ", ".join(f"{c} {x['placed']}/{x['layouts']}" for c, x in values["by_target"].items())
        lines.append(f"  {policy} V3: {values['placed']}/{values['layouts']} "
                     f"({values['placement_pct']:.1f}%). {colors}.")
    lines.extend(["", f"Target selection on the same layouts | {report['selector']}"])
    for bid, (policy, _) in BATCHES.items():
        values = report["batches"][bid]
        n = values["layouts"]
        lines.append(f"  {policy}: GPT {values['gpt_correct']}/{n}, rule {values['rule_correct']}/{n}, "
                     f"median GPT time {values['median_gpt_ms'] / 1000:.2f} s.")
    lines.extend(["", "V5 historical reference | eight two-cube demonstrations and 5,000 extra updates"])
    for name, values in report["v5"].items():
        lines.append(f"  {name}: correct first physical choice {values['first_choice_correct']}/{values['trials']}, "
                     f"placed {values['placed']}/{values['trials']}.")
    lines.append("\nSee data/README.md for metric definitions and data/final_results.csv for the layout results.")
    return "\n".join(lines)
