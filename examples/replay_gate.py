"""Recompute four transfer events from reduced real-world observation traces."""

import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from b601_gpt_pnp.planner import selected_color
from b601_gpt_pnp.transfer import TransferGate

RUNS = (("act", "C02"), ("act", "C04"), ("smol", "C06"), ("smol", "C08"))


def replay_gate(batch, trial):
    """Compare reconstructed events to the field record only after inference."""
    if (batch, trial) not in RUNS:
        raise ValueError("No reduced trace for this request")
    records = json.loads((ROOT / "data" / "guided.json").read_text(encoding="utf-8"))
    row, = [r for b in records["batches"] if b["id"] == batch
            for r in b["rows"] if r["case_id"] == trial]
    gate = TransferGate(selected_color(row["gpt_decision"]))
    chunk_size = 100 if batch == "act" else 50
    path = ROOT / "examples" / "traces" / f"{batch}_{trial}.csv"
    queued = 0
    with path.open(newline="", encoding="utf-8") as stream:
        for sample in csv.DictReader(stream):
            if gate.stop is not None:
                raise ValueError("Unexpected samples after the stop observation")
            frame = int(sample["frame"])
            # J1/J5/J6 have no effect on the detector and are omitted from the trace.
            q = [0, float(sample["j2_deg"]), float(sample["j3_deg"]),
                 float(sample["j4_deg"]), 0, 0, float(sample["j7_deg"])]
            w = [int(sample[k]) / (123 * 93) for k in ("blue_pixels", "orange_pixels")]
            if gate.update(frame, q, w):
                if queued == 0:
                    queued = chunk_size
                queued -= 1
    if (gate.report() != row["transfer"] or gate.stop != row["actions"]
            or chunk_size != row["chunk_size"] or queued != row["cancelled_actions"]):
        raise ValueError(f"Replay differs from the archived stop for {batch}/{trial}")
    return dict(batch=batch, trial=trial, target=gate.target, **gate.report(), cancelled=queued)


if __name__ == "__main__":
    for key in RUNS:
        print(json.dumps(replay_gate(*key)))
