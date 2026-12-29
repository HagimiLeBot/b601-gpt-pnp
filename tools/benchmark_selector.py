#!/usr/bin/env python3
"""Compare two text prompts on eight archived requests. Defaults to read-only offline scoring."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from b601_gpt_pnp import planner

MODEL = "gpt-6.3-astra"
PROMPTS = {"v1": planner.PROMPT, "v2": planner.LOWER_ROW_PROMPT}
TIMEOUT = 25


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=planner.unique)


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def load_study():
    """Check the archive and separate evaluation labels from the public stimuli."""
    cases = _read(ROOT / "data" / "cases.json")
    rows = _read(ROOT / "data" / "astra.json")["rows"]
    _check([x["ordinal"] for x in cases] == list(range(1, 9)), "Unexpected case list")
    labels = {}
    inputs = []
    for case in cases:
        cid = f"C{case['ordinal']:02d}"
        colors = case["colors"]
        text = case["instruction"]
        _check(sorted(colors) == ["blue", "orange"] and case["target"] in colors, "Invalid order")
        _check(isinstance(text, str) and 0 < len(text.strip()) <= 240, "Invalid instruction")
        labels[cid] = "pick_" + case["target"]
        inputs.append({"id": cid, "order": colors, "instruction": text})
    index = {(r["prompt"], r["id"]): r for r in rows}
    _check(len(index) == len(rows) == 16, "Expected 16 distinct archived replies")
    for version, prompt in PROMPTS.items():
        for spec in inputs:
            row = index.get((version, spec["id"]))
            _check(row is not None and all(row[key] == v for key, v in spec.items()),
                   "Archived input mismatch")
            _check(row["model_requested"] == MODEL and row["prompt_sha256"] == _digest(prompt),
                   "Archived model or prompt mismatch")
            _check(row["decision"] in planner.DECISIONS and _valid_latency(row["latency_ms"]),
                   "Invalid archived response")
    return inputs, labels, rows


def _valid_latency(value):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value < 1000 * TIMEOUT


def _schedule(inputs, versions):
    for i, spec in enumerate(inputs):
        # Alternate which prompt goes first, matching the original two-prompt run.
        for version in (("v2", "v1") if i % 2 == 0 else ("v1", "v2")):
            if version in versions:
                yield version, spec


def _classify(version, spec):
    row = dict(id=spec["id"], prompt=version, model_requested=MODEL,
               prompt_sha256=_digest(PROMPTS[version]), order=list(spec["order"]),
               instruction=spec["instruction"])
    started = time.monotonic()
    try:
        # Only this text and the observed color order enter the request payload.
        reply = planner.propose(spec["instruction"], list(spec["order"]), live=True,
                                lower_row=version == "v2", timeout=TIMEOUT, model=MODEL)
        _check(reply["model"] == MODEL and reply["decision"] in planner.DECISIONS
               and _valid_latency(reply["latency_ms"]), "Invalid reply")
        row.update(decision=reply["decision"], latency_ms=reply["latency_ms"])
    except (RuntimeError, OSError, ValueError, TypeError, KeyError):
        # Record the miss once. Never store raw CLI output, private paths or exceptions.
        row.update(decision=None, error="no_valid_decision",
                   latency_ms=round((time.monotonic() - started) * 1000, 1))
    return row


def run_live(inputs, versions, output, *, live=False):
    """Reserve a new file before the first billable request. Never overwrite a prior run."""
    _check(live is True and output is not None, "Live calls require --live and --output")
    schedule = list(_schedule(inputs, versions))
    _check(len(schedule) in (8, 16) and len({(v, s["id"]) for v, s in schedule}) == len(schedule),
           "Invalid request schedule")
    result = {"scope": "Text-only selector replay. No physical trial.", "complete": False, "rows": []}
    with output.open("x", encoding="utf-8") as stream:
        print(f"Live mode: {len(schedule)} Codex requests. Network access and charges or usage "
              "limits may apply. No automatic retries.", file=sys.stderr, flush=True)
        try:
            for version, spec in schedule:
                result["rows"].append(_classify(version, spec))
            result["complete"] = True
        finally:
            json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
    return result["rows"]


def score(rows, labels, versions):
    summary = {}
    for version in versions:
        batch = [r for r in rows if r["prompt"] == version]
        _check(len(batch) == len(labels) and {r["id"] for r in batch} == set(labels), "Missing trial")
        summary[version] = {
            "correct": sum(r["decision"] == labels[r["id"]] for r in batch),
            "requests": len(batch),
            "no_valid_decision": sum(r["decision"] is None for r in batch),
            "median_ms": round(statistics.median(r["latency_ms"] for r in batch), 2),
        }
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--version", choices=("v1", "v2", "both"), default="both")
    parser.add_argument("--live", action="store_true",
                        help="send 8 or 16 new Codex requests over the network. Usage charges may apply")
    parser.add_argument("--output", type=Path, help="new JSON file for an explicitly requested live run")
    args = parser.parse_args(argv)
    if args.live != (args.output is not None):
        parser.error("--live and --output must be used together")
    versions = tuple(PROMPTS) if args.version == "both" else (args.version,)
    try:
        inputs, labels, rows = load_study()
        if args.live:
            rows = run_live(inputs, versions, args.output, live=args.live)
        result = {"source": "live" if args.live else "archive", "model_requested": MODEL,
                  "selection": score(rows, labels, versions)}
    except (OSError, TypeError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
