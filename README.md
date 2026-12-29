# Selective Robotic Grasping with Hierarchical GPT Decision-Making and Frozen Visuomotor Policies

**Hierarchical control with ACT and SmolVLA in two-cube scenes**

[V3 dataset on Hugging Face](https://huggingface.co/datasets/HagimiLeBot/b601-pnp-v3) · [Results by layout](data/final_results.csv) · [Full study (PDF)](reports/GPT_Guided_Selective_Pick_and_Place_ACT_SmolVLA.pdf) · [Editable report](reports/GPT_Guided_Selective_Pick_and_Place_ACT_SmolVLA.docx) · [Two-page guide](docs/guide.pdf) · [Trial sheets](layouts/eight_trials.pdf) · [V1–V5 project](https://github.com/HagimiLeBot/b601-pnp)

**What changed with GPT?** Across eight selected layout records per policy, GPT identified the target on 8/8 requests and phrase rules on 3/8. With local visual guidance and frozen V3 weights, ACT completed 7/8 placements and SmolVLA completed 3/8. Neither policy required new demonstrations or training.

The operator says *“Leave the blue one alone. Move the other block into the central box.”* A local detector sees orange on the left and blue on the right. `gpt-6.1-terra` selects orange. Local code hides the distractor on a copy of the overhead image and can make the remaining target look blue to the frozen V3 policy. The wrist view stays untouched. A release detector ends the episode after one transfer.

| C02 · starting view | ACT holding orange | After the arm returned |
|---|---|---|
| ![Two cubes at the bottom of the mat](docs/figures/a02_start.png) | ![Orange between the fingers](docs/figures/a02_wrist.png) | ![Orange inside the central rectangle](docs/figures/a02_end.png) |

## Training data and control hierarchy

Both checkpoints use the same [V3 single-blue demonstrations on Hugging Face](https://huggingface.co/datasets/HagimiLeBot/b601-pnp-v3). The dataset contains 80 episodes and 36,384 frames. To reproduce the split, use the episode IDs in `manifest.json`. The storage split named `train` includes all 80 episodes. Reserve IDs 16–23 and 56–63 for validation and train on the other 64. The samples in this repository support evaluation. Offline replay does not require the training dataset.

![A language target passes through local vision to the frozen policy and then the motor controller](docs/figures/control_hierarchy.png)

- **S2 · Target selection.** Once per request, `gpt-6.1-terra` reads the Chinese command and ordered color names from the detector. It chooses one color or asks for clarification. Images stay local.
- **S1 · Motion prediction.** Local vision hides the distractor on the policy copy and can remap the target color. ACT V3 (60K) predicts 100 steps at a time. SmolVLA V3 (20K) predicts 50. A laptop RTX 4050 with 6 GiB ran one policy at a time.
- **S0 · Execution.** The Seeed driver sends joint and gripper targets to DM motors over CAN and reads their state. The host loop targets 30 Hz.

The labels describe functions, following [Helix](https://www.figure.ai/news/helix) and [Helix 02](https://www.figure.ai/news/helix-02). Here the selection is discrete and the S0 role is handled by the existing driver and motor controllers.

## What happened on the robot

| System | Extra two-cube demos | Additional updates | Blue | Orange | Completed layouts |
|---|---:|---:|---:|---:|---:|
| **GPT + ACT V3** | 0 | 0 | 4/4 | 3/4 | **7/8 (87.5%)** |
| **GPT + SmolVLA V3** | 0 | 0 | 3/4 | 0/4 | **3/8 (37.5%)** |
| V5 ACT | 8 | 5,000 | 2/4 | 0/4 | 2/8 (25.0%) |
| V5 SmolVLA | 8 | 5,000 | 2/4 | 1/4 | 3/8 (37.5%) |

The operator chose one final execution per policy and layout ID after reviewing the outcomes. Four target and position combinations each appear twice. These [layout results](data/README.md) describe the selected records and cannot estimate first-attempt success. The [historical V5 comparison](https://github.com/HagimiLeBot/b601-pnp/blob/main/docs/iteration.md) used different training, image processing and stopping conditions. The rule baseline never drove the arm. The full placement difference therefore cannot be attributed to GPT alone.

- **Target selection.** GPT chose the correct color on all eight requests for both policies. In C05, “lower left” referred to the blue cube. ACT and SmolVLA both placed it in the center box.
- **Action.** Changing the requested side on eight fixed observations moved the first-chunk score in the expected direction eight times for both policies. The scores landed on opposite sides for ACT 8/8 and SmolVLA 2/8.
- **Outcome.** In C06, GPT correctly chose the right orange cube for both policies. ACT stopped manually with no confirmed transfer. SmolVLA released the left blue cube. SmolVLA's other three orange failures did not establish a completed transfer of either color.

## Is the problem color, language or position?

| C02 · raw overhead | Hide blue only | Also map orange to blue |
|---|---|---|
| ![Original pair](docs/figures/c02_raw.png) | ![Orange remains intact](docs/figures/c02_hidden.png) | ![The original orange site now appears blue](docs/figures/c02_normalized.png) |

We held wrist images, state and random seeds fixed and measured the direction of the first predicted action chunk. Hiding blue increased ACT's orange-side count from 3/8 to 8/8 with orange pixels intact. SmolVLA started to the right on all eight raw views under either color word. Switching just the word changed the side on **0 of 24** image pairs. These tests leave open how shape, occlusion and later predictions affect a grasp.

[Read the controlled comparisons and primary research](docs/evidence.md). For an interactive view, extract the project, keep its folders together and open [the eight trials](docs/explore.html) or [the color and language experiment](docs/appearance.html) in a browser. Both pages work locally. A repository viewer may show HTML source until you download it.

## Reproduce the measurements

Run from the unmodified project directory with Python 3.11 or 3.12. These checks use only the standard library. Run the snapshot check before writing any files in the directory.

```bash
python3 -B tools/verify_snapshot.py
python3 -B -m b601_gpt_pnp
python3 -B -m b601_gpt_pnp.ablation
python3 -B -m b601_gpt_pnp.appearance
python3 -B tools/benchmark_selector.py
```

Optional image and release replay uses NumPy and OpenCV. Use an environment with those packages or install [requirements.txt](requirements.txt). The preview paths below should be new files.

```bash
python3 -m pip install -r requirements.txt
python3 -B examples/replay.py --trial C06 --output ../orange-input.png
python3 -B examples/replay.py --trial C06 --pick blue --output ../blue-input.png
python3 -B examples/replay_gate.py
python3 -B -m unittest discover -s tests -v
```

The default commands never contact GPT or connect to hardware. The [optional inference guide](tools/README.md) covers rerunning the policies with local weights and CUDA. A separate text-only study requested `gpt-6.3-astra` on the same eight items and scored 8/8. The archive labels these calls separately from the physical study. Opting into new language requests needs compatible authenticated access and may incur charges.

## Find the implementation

| Question | Files |
|---|---|
| Which Chinese command and observed order did GPT see? | [Case definitions](data/cases.json) · [Planner](b601_gpt_pnp/planner.py) · [Phrase baseline](b601_gpt_pnp/rule_baseline.py) |
| How do hiding, recoloring and reacquisition work? | [Vision](b601_gpt_pnp/vision.py) · [Color transformation](b601_gpt_pnp/_color.py) · [Method](docs/method.md) |
| How are predictions queued and stopped? | [Policy adapter](b601_gpt_pnp/policy.py) · [Transfer detector](b601_gpt_pnp/transfer.py) · [Four recorded traces](examples/traces/) |
| What can be recomputed? | [Scoring](b601_gpt_pnp/results.py) · [Paired directions](b601_gpt_pnp/ablation.py) · [Appearance](b601_gpt_pnp/appearance.py) · [Local inference](tools/project_policy.py) |
| How was the comparison run? | [Layout protocol](layouts/README.md) · [Results and provenance](data/README.md) · [Tests](tests/) |

## Scope and licensing

This release includes the selection and policy-input pipeline, a queue adapter, release detection, de-identified records, selected images, sparse feedback traces and evaluation code. It omits the hardware driver, private calibration, credentials, raw recordings, model weights and actuator command streams. Image masks assume this particular camera and mat. The modified image belongs only in the prediction path.

Original code and scripts use the [MIT License](LICENSE). The report, guides, layouts, images and example records are outside that code license. Third-party models and tools retain their own terms. The linked V3 training data are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [V5 two-cube dataset](https://huggingface.co/datasets/HagimiLeBot/b601-pnp-v5) belongs to the historical comparison only.
