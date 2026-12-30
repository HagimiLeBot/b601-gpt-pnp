# How a color choice changes a frozen policy

A policy trained on a single blue cube needs a way to tell which object matters in a two-cube image. The Robot-Use Agent (RUA) selects a target color once at the start of each transfer (S2). Local code then changes the input **seen by the next policy prediction**. The action queue explains why a correct selection can still end in a wrong grasp.

## Reproduce the intervention

Run from the repository root with Python 3.11 or 3.12. The vision demo needs NumPy and OpenCV. Skip the install line if `cv2` and `numpy` are already available.

```bash
python3 -m pip install "numpy>=1.24" "opencv-python-headless>=4.8"
python3 -B examples/replay.py --trial C06 --output orange-input.png
python3 -B examples/replay.py --trial C06 --pick blue --output blue-input.png
python3 -B examples/replay_gate.py
python3 -B -m unittest discover -s tests -v
```

Compare [the unmodified C06 start frame](../examples/frames/C06.png) with the two generated images. The raw order is blue on the left and orange on the right. The speaker changes the instruction from blue to orange. With the recorded S2 choice, the left cube is hidden and the **right** cube appears blue to the policy. The counterfactual keeps the left cube. Each command writes a new PNG and refuses to overwrite an existing file.

The [eight source images](../examples/frames/) are pre-rollout overhead snapshots from the executed SmolVLA trials. Each image corresponds to the selected record for that layout ID. A snapshot and the first inference observation can be milliseconds apart. Their pixel hashes need not match. The replay illustrates the transformation on these real snapshots, without claiming to regenerate the trained model's actions.

## 1. Separate interpretation from motion

[The planner](../b601_gpt_pnp/planner.py) retains the original Chinese prompts, including wording, newlines and JSON format. Each selected execution carries a prompt name and SHA-256 digest in [guided.json](../data/guided.json). The general prompt uses the observed color order. The lower-row prompt also specifies that both candidates occupy the lower row. For C05, “lower left” identifies the blue cube. Both policies placed it.

Only the original request and detected left-to-right color list are serialized as task data. No image, case number, expected color, checkpoint, joint state or sheet code enters the classifier. The [baseline](../b601_gpt_pnp/rule_baseline.py) uses the same two inputs. It measures the performance of this particular set of Chinese phrase patterns. It cannot replace an abstention or control an arm. The field procedure checked the expected answer **after** the two decisions were logged. It blocked unapproved choices, stale decisions and invalid layouts before requiring local operator confirmation.

The example defaults to [archived decisions](../data/guided.json). A counterfactual `--pick` bypasses language classification. To issue a *new* request, an operator with a compatible, authenticated Codex CLI can explicitly opt in.

```bash
python3 -B examples/replay.py --trial C06 --live
```

This optional mode uses the network and may incur charges. It requests the model ID recorded in these trials, `gpt-6.1-terra`. Availability and CLI features depend on your environment. Use `--live --model YOUR_MODEL_ID` for a separate experiment. It sends one request using the chosen model. Non-pick replies, timeouts, malformed output, tool calls and multiple replies stop this example. Neither the offline demo nor live text classification opens a camera or serial port.

## 2. Feed a model-only copy

The algorithms are tied to a **640 × 480 RGB frame** with the same overhead perspective, mat polygon and lighting. OpenCV's default image loader returns BGR. Convert that image to RGB before calling the library. For these fixtures, [observed_order](../b601_gpt_pnp/vision.py) checks the two silhouettes against measured lower-row centers near (189, 325) and (259, 317) pixels. This compact offline check combines the visibility filter with the six-pixel site tolerance. The operator workflow also checked consecutive live frames and orientation.

1. At a stable start, [local inpainting](../b601_gpt_pnp/_color.py) covers the distractor and part of its shadow. For an orange request, its model-facing appearance is mapped to the visible blue reference using hue and brightness statistics. The target stays in place.
2. [The start filter](../b601_gpt_pnp/_initial.py) watches for changed contours, tool edges, shadows or displacement. [Dynamic tracking](../b601_gpt_pnp/vision.py) falls back to raw copies when the view becomes unreliable. It never paints a remembered mask through an occlusion.
3. After a loss, both objects must be found on three stable frames before masking resumes. A lost target or a center shift over three pixels retires orange-to-blue mapping for that request. Reacquisition can still hide the distractor.
4. The original wrist image and measured state are preserved. The policy copy is unsuitable for operator monitoring or collision detection.

| Frozen checkpoint | Prediction length | Inputs at a queue refill |
|---|---:|---|
| ACT V3, step 60,000 | 100 | Overhead copy, raw wrist view and state. No language input. |
| SmolVLA V3, step 20,000 | 50 | The same views and state, plus an English task. An orange cube mapped to blue receives the blue task. Raw orange or reacquired unmodified orange receives the orange task. |

[The archived chunk records](../data/chunks.json) contain the actual frame index, mode, color-token ID and source/input hashes for each refill. IDs 4461 and 10245 correspond to blue and orange in this experiment's tokenizer. They are not portable vocabulary constants.

## 3. Supply a predictor

[GuidedPolicy](../b601_gpt_pnp/policy.py) exposes the observation and queue semantics without the private device stack. The original synchronous inference engine owned the action queue. This adapter owns the queue directly. Instantiate it once per request and pass a callable that predicts a complete CPU array with shape `(100, 7)` or `(50, 7)`. If the checkpoint wrapper already buffers actions, use its full-chunk prediction interface so there is only one queue. Keep the training-time state normalization, image transforms and output conversion in that callable.

```python
import cv2
import numpy as np
from b601_gpt_pnp.policy import GuidedPolicy
from b601_gpt_pnp.vision import observed_order

# An interface test with a dummy predictor. No checkpoint or motor commands.
rgb = cv2.cvtColor(cv2.imread("examples/frames/C06.png"), cv2.COLOR_BGR2RGB)
wrist = np.zeros_like(rgb)
state = np.zeros(7)
def inspect(batch):
    print(batch.task, batch.front_rgb.shape)
    return np.zeros((50, 7), dtype=np.float32)

policy = GuidedPolicy("smol", "orange", observed_order(rgb)[0], inspect)
prediction = policy.step(rgb, wrist, state)
assert prediction.shape == (7,) and policy.remaining == 49
policy.close()
assert policy.remaining == 0
```

Visibility and release checks run on every observation. An existing chunk is consumed until empty unless the gate stops the request. A change to the image can affect the **next** prediction. It does not retroactively change the actions already in the queue. This release contains no weights, actuator code, controller configuration or autonomous retreat procedure.

## 4. Replay the one-transfer stop

[TransferGate](../b601_gpt_pnp/transfer.py) uses measured motor angles and the blue and orange area fractions in a 123 × 93 pixel crop of the raw wrist view. It checks opening, a stable partial closure with arm travel, reopening, and clearance of the held color. It also stops on a wrong-color release. A stop inhibits all future predictions for this request. The hardware study separately handled withdrawal, homing, disconnect and post-home evidence.

The [four reduced traces](../examples/traces/) retain J2, J3, J4 and J7 feedback in degrees, rounded to four decimals, and counts of blue and orange wrist pixels. The omitted joints do not enter the decision. Angles are observations, not commands. Counts were recomputed from decoded wrist frames, so they can differ from live raw pixels. The final row is the stop observation stored in the trial log. It has no associated command or recorded video frame. Indexing starts at zero.

| Trial | Requested / held | Held | Reopening | First withheld action | Queue discarded |
|---|---|---:|---:|---:|---:|
| ACT C02 | Orange / orange | 248 | 301 | 355 | 45 |
| ACT C04 | Blue / blue | 242 | 295 | 356 | 44 |
| SmolVLA C06 | Orange / blue | 457 | 502 | 529 | 21 |
| SmolVLA C08 | Blue / blue | 246 | 280 | 318 | 32 |

The [gate replay](../examples/replay_gate.py) reconstructs these events from the traces and compares the results with the logs. All four match at the recorded frame indices. The examples cover three target releases and one wrong-color release. They test the detector on these traces. They cannot establish its accuracy on other recordings.

## What a successful replay establishes

A replay can verify measured color order, preservation of the raw image, distinct policy inputs for different targets, queue timing and release detection. It cannot establish that a new grasp will succeed. A detected release can occur outside the box. An operator can also reset the scene before a later photograph. Keep target selection, observed held color, post-home location and operator verdict as separate fields.

