"""Reproduce a model input from one real SmolVLA start image, without a robot."""

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from b601_gpt_pnp import planner, rule_baseline
from b601_gpt_pnp.policy import network_task
from b601_gpt_pnp.vision import DynamicTarget, observed_order


def load_request(trial):
    """Read the selected SmolVLA record and its matching overhead image."""
    data = json.loads((ROOT / "data" / "guided.json").read_text(encoding="utf-8"))
    batch = "smol"
    record, = [row for b in data["batches"] if b["id"] == batch
               for row in b["rows"] if row["case_id"] == trial]
    if record["outcome"] != "recorded":
        raise ValueError("No executed request for this image")
    blob = (ROOT / "examples" / "frames" / f"{trial}.png").read_bytes()
    bgr = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Cannot decode {trial}.png")
    return batch, record, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def replay(trial, *, live=False, pick=None, model=planner.DEFAULT_MODEL):
    """Run the original order detector and an isolated first-frame intervention."""
    if trial not in {f"C{n:02d}" for n in range(1, 9)}:
        raise ValueError("Unknown trial")
    if live and pick is not None:
        raise ValueError("Choose a live classifier or a counterfactual color")
    batch, record, raw = load_request(trial)
    order = observed_order(raw)
    if order != record["observed_colors"]:
        raise ValueError("Measured order differs from the archived observation")
    text = record["instruction"]
    shadow = rule_baseline.decide(text, {"order": order, "uncertain": False})
    if shadow != record["rule_decision"]:
        raise ValueError("Shadow baseline differs from the experiment")
    if live:
        proposal = planner.propose(text, order, live=True, model=model)
        source, decision, model_id = "live", proposal["decision"], proposal["model"]
    elif pick is not None:
        source, decision, model_id = "counterfactual", f"pick_{pick}", None
    else:
        source, decision, model_id = "archived", record["gpt_decision"], record["gpt_model"]

    color = planner.selected_color(decision)
    policy_rgb, meta = DynamicTarget(color, order[0]).apply(raw)
    return policy_rgb, {
        "batch": batch, "trial": trial, "instruction": text, "observed_colors": order,
        "source": source, "model": model_id, "decision": decision, "shadow": shadow,
        "act_task": network_task("act", color, meta["normalized"]),
        "smolvla_task": network_task("smol", color, meta["normalized"]),
        "view": meta,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", choices=[f"C{n:02d}" for n in range(1, 9)], default="C06")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pick", choices=["blue", "orange"], help="override the recorded choice offline")
    group.add_argument("--live", action="store_true",
                       help="send the text and observed order once through an authenticated Codex CLI")
    parser.add_argument("--model", help="override the requested model ID for --live only")
    parser.add_argument("--output", type=Path, help="save the policy RGB copy to a new PNG file")
    args = parser.parse_args()
    if args.model is not None and not args.live:
        parser.error("--model requires --live")
    if args.output and (args.output.suffix.lower() != ".png" or args.output.exists()
                        or not args.output.parent.is_dir()):
        parser.error("--output must name a new .png file in an existing directory")
    try:
        rgb, report = replay(args.trial, live=args.live, pick=args.pick,
                             model=args.model if args.model is not None else planner.DEFAULT_MODEL)
        if args.output:
            ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            if not ok:
                raise OSError("PNG encoding failed")
            with args.output.open("xb") as out:
                out.write(encoded.tobytes())
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
