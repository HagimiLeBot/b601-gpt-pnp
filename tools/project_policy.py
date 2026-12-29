#!/usr/bin/env python3
"""Optional CUDA replay of a frozen policy. Only dimensionless projections leave inference."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OBS = ROOT / "examples" / "observations"
FRONT, WRIST = "observation.images.front", "observation.images.side"
TASK = "Pick up the blue cube and place it inside the large dashed rectangle in the center of the mat."


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def configure(args):
    """Set offline flags before importing any model or Hub libraries."""
    os.environ.update(
        HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false",
        CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
    )
    if args.hub_cache:
        cache = args.hub_cache.expanduser().resolve(strict=True)
        require(cache.is_dir(), "Expected the root of the local Hugging Face Hub cache")
        os.environ.update(HF_HUB_CACHE=str(cache), HUGGINGFACE_HUB_CACHE=str(cache))
    path = args.checkpoint.expanduser().resolve(strict=True)
    require(path.is_dir(), "Pass a local pretrained_model directory")
    spec = read(OBS / "projection.json")[args.policy]
    if args.exploratory:
        require((path / "model.safetensors").is_file(), "Local model.safetensors missing")
        print("Exploratory checkpoint. Projection anchors were fit on different weights.", file=sys.stderr)
    else:
        for name, expected in spec["checkpoint_sha256"].items():
            require(digest(path / name) == expected, f"Unexpected checkpoint file: {name}")
    return path, spec


def appearance_views(front, order):
    """Keep the orange site fixed. Match the original first-frame edit exactly."""
    import cv2
    import numpy as np
    from b601_gpt_pnp import _initial as region
    from b601_gpt_pnp._color import _detect, _edit
    from b601_gpt_pnp.vision import DynamicTarget

    normalized, meta = DynamicTarget("orange", order[0]).apply(front.copy())
    require(meta["hidden"] and meta["normalized"] and meta["reason"] == "stable_start",
            "Expected stable initial orange guidance")
    x, y, right, bottom, top = region._X, region._Y, region._R, region._B, region._TOP
    hsv = cv2.cvtColor(front[top:bottom, x:right], cv2.COLOR_RGB2HSV)[y-top:]
    masks, info = _detect(hsv, "front")
    require(info["status"] == "ok" and info["left_color"] == order[0], "Invalid color mask")
    patch = front[y:bottom, x:right]
    hidden = front.copy()
    hidden[y:bottom, x:right] = _edit(patch, hsv, masks, info, "front", "orange", False)
    require(info["normalized_px"] == 0 and info["removed_px"] > 0, "Unexpected mask mode")
    reconstructed = front.copy()
    reconstructed[y:bottom, x:right] = _edit(patch, hsv, masks, info, "front", "orange", True)
    require(np.array_equal(reconstructed, normalized), "Normalized view diverged from field transform")
    target = masks["orange"] != 0
    require(np.array_equal(hidden[y:bottom, x:right][target], patch[target]), "Orange pixels changed")
    erased = np.any(hidden != front, axis=2)
    recolored = np.any(normalized != hidden, axis=2)
    require(erased.any() and recolored.any() and not np.any(erased & recolored),
            "Distractor removal and target normalization must change disjoint pixels")
    return {"raw": front, "hidden": hidden, "normalized": normalized}


def evaluate(policy, path, spec, appearance=False):
    import cv2
    import numpy as np
    import torch
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies import prepare_observation_for_inference
    from lerobot.policies.factory import get_policy_class, make_pre_post_processors
    from lerobot.utils.constants import OBS_ENV_STATE, OBS_LANGUAGE_TOKENS, OBS_STATE

    sys.path.insert(0, str(ROOT))
    from b601_gpt_pnp.vision import DynamicTarget, observed_order

    require(torch.cuda.is_available(), "CUDA is required to reproduce the matched noise draws")
    smol = policy == "smol"
    length = 50 if smol else 100
    seeds = spec["seeds"]
    require(seeds == ([1103, 2207, 3301, 4409, 5501, 6607] if smol else [None]), "Seed list changed")
    cfg = PreTrainedConfig.from_pretrained(path, local_files_only=True, cli_overrides=["--device=cuda"])
    cfg.pretrained_path = path
    require(cfg.type == ("smolvla" if smol else "act") and not cfg.use_peft,
            "Expected a fully materialized ACT or SmolVLA checkpoint")
    require(cfg.n_action_steps == cfg.chunk_size == length, "Unexpected policy horizon")
    mapping = {FRONT: "observation.images.camera1", WRIST: "observation.images.camera2"}
    expected = {OBS_STATE, *(mapping.values() if smol else mapping.keys())}
    require(set(cfg.input_features) == expected and tuple(cfg.input_features[OBS_STATE].shape) == (7,),
            "Unexpected observation schema")
    if not smol:
        # The checkpoint already contains the backbone. Avoid a torchvision download.
        cfg.pretrained_backbone_weights = None
    net = get_policy_class(cfg.type).from_pretrained(
        path, config=cfg, local_files_only=True, revision=cfg.pretrained_revision,
    ).to("cuda").eval()
    overrides = {"device_processor": {"device": "cuda"}}
    if smol:
        overrides["rename_observations_processor"] = {"rename_map": mapping}
        noise = [torch.randn((1, length, cfg.max_action_dim), device="cuda",
                             generator=torch.Generator(device="cuda").manual_seed(seed))
                 for seed in seeds]
    pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=path,
                                         preprocessor_overrides=overrides)
    # The stored affine form is equivalent to projecting on the two reference means.
    # There are no per-step reference commands in the released calibration.
    w = np.asarray(spec["weights"], dtype=np.float64).reshape(20, 6)
    require(np.isfinite(w).all() and np.isfinite(spec["offset"]), "Invalid projection")

    def image(file, checksum):
        require(digest(file) == checksum, f"Changed observation: {file.name}")
        frame = cv2.imread(str(file), cv2.IMREAD_COLOR)
        require(frame is not None and frame.shape == (480, 640, 3), "Expected 640 x 480 color image")
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    @torch.inference_mode()
    def score(observation, index, cue="blue"):
        net.reset()
        pre.reset()
        post.reset()
        inputs = pre(prepare_observation_for_inference(
            {k: v.copy() for k, v in observation.items()}, torch.device("cuda"), TASK.replace("blue", cue),
            "seeed_b601_dm_follower",
        ))
        require(OBS_ENV_STATE not in inputs, "Unexpected environment state")
        kwargs = {}
        if smol:
            token = {"blue": 4461, "orange": 10245}[cue]
            require(inputs[OBS_LANGUAGE_TOKENS][0, 3].item() == token, "Unexpected task token")
            kwargs["noise"] = noise[index].clone()
        else:
            require(OBS_LANGUAGE_TOKENS not in inputs, "Unexpected ACT language input")
        prediction = post(net.predict_action_chunk(inputs, **kwargs).clone())
        require(tuple(prediction.shape) == (1, length, 7) and torch.isfinite(prediction).all().item(),
                "Invalid policy output")
        tail = prediction[0, -20:, :6].cpu().numpy().astype(np.float64)
        return round(float(np.sum(tail * w) + spec["offset"]), 6)

    rows = []
    starts = read(OBS / "starts.json")
    require([s["case"] for s in starts] == [f"C{i:02d}" for i in range(1, 9)], "Unexpected start IDs")
    for s in starts:
        name = s["case"] + ".png"
        front = image(ROOT / "examples" / "frames" / name, s["front_sha256"])
        wrist = image(OBS / name, s["wrist_sha256"])
        state = np.asarray(s["state_deg"], dtype=np.float32)
        require(state.shape == (7,) and np.isfinite(state).all(), "Invalid initial state")
        order = observed_order(front)
        require(order == s["order"] and sorted(order) == ["blue", "orange"], "Layout mismatch")
        row = {"case": s["case"], "order": order}
        if appearance:
            for view, rgb in appearance_views(front, order).items():
                observation = {FRONT: rgb, WRIST: wrist, OBS_STATE: state}
                if smol:
                    row[view] = {cue: [score(observation, i, cue) for i in range(len(seeds))]
                                 for cue in ("blue", "orange")}
                else:
                    row[view] = {"none": [score(observation, 0)]}
            rows.append(row)
            continue
        for color in order:
            rgb, meta = DynamicTarget(color, order[0]).apply(front.copy())
            require(meta["hidden"] and meta["normalized"] == (color == "orange"), "Invalid start mask")
            observation = {FRONT: rgb, WRIST: wrist, OBS_STATE: state}
            row[color] = [score(observation, i) for i in range(len(seeds))]
        rows.append(row)
    return {"policy": policy, "seed": seeds, "rows": rows}


def compare(result, appearance=False):
    """The saved scores are opened only after all fresh inferences have finished."""
    if appearance:
        expected = read(ROOT / "data" / "appearance.json")[result["policy"]]
    else:
        expected = read(ROOT / "data" / "direction.json")[result["policy"]]["matched_starts"]
    require(expected["seed"] == result["seed"], "Mismatched seeds")
    differences = []
    for a, b in zip(result["rows"], expected["rows"], strict=True):
        require(a["case"] == b["case"] and a["order"] == b["order"], "Mismatched case")
        if appearance:
            for view in ("raw", "hidden", "normalized"):
                for cue in (("blue", "orange") if result["policy"] == "smol" else ("none",)):
                    differences.extend(abs(x-y) for x, y in zip(a[view][cue], b[view][cue], strict=True))
            continue
        for color in a["order"]:
            differences.extend(abs(x - y) for x, y in zip(a[color], b[color], strict=True))
    worst = max(differences)
    require(worst <= 0.0001, f"Projection mismatch: maximum absolute difference {worst:.6g}")
    print(f"Checked {len(differences)} scores. Maximum absolute difference {worst:.6g}.", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", choices=["act", "smol"])
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local pretrained_model folder")
    parser.add_argument("--hub-cache", type=Path, help="Existing Hub cache for SmolVLA")
    parser.add_argument("--appearance", action="store_true",
                        help="Hold the orange site fixed and vary distractor, appearance and task text")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Compare replays with published scores")
    mode.add_argument("--exploratory", action="store_true",
                      help="Allow compatible substitute weights with the original calibration")
    args = parser.parse_args()
    try:
        path, spec = configure(args)
        with redirect_stdout(sys.stderr):  # keep library diagnostics out of the JSON stream
            result = evaluate(args.policy, path, spec, args.appearance)
        if args.check:
            compare(result, args.appearance)
    except (ImportError, KeyError, OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    result["checkpoint_verified"] = not args.exploratory
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
