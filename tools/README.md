# Optional replay with local V3 checkpoints

[project_policy.py](project_policy.py) answers a narrow question. On the same starting scene, does switching the selected cube move the first predicted action chunk toward the other side? It runs policy inference from local files, without calling the S2 language model, accessing a camera or connecting to a robot driver. The output is a small JSON file of dimensionless direction scores.

For a CPU-only check of the archived scores, run `python3 -B -m b601_gpt_pnp.ablation` from the repository root. The rest of this guide covers *new* predictions. The paired replay needs a CUDA device and the original policy checkpoints. Checkpoints, model caches and hardware software are not bundled.

## Requirements

Use separate environments for the two policies. The reference runs used Python 3.12.16 on Linux and an NVIDIA GeForce RTX 4050 Laptop GPU. Both environments used the Seeed-Projects LeRobot fork, commit `d490e472a5d1a207cfe0255caaaf74b6d66e4656`, reporting version 0.7.1. Install that checkout and its dependencies in advance. Use the `smolvla` extra in the SmolVLA environment. The following are the relevant versions in the tested environments.

| Component | ACT and SmolVLA | SmolVLA only |
|---|---|---|
| Inference | torch 2.10.0+cu128, torchvision 0.25.0+cu128 | transformers 5.22.2, accelerate 1.15.0 |
| Images and arrays | numpy 2.2.6, opencv-python-headless 4.13.0.92 | |
| Processors and files | safetensors 0.8.0, draccus 0.11.6, huggingface-hub 2.6.0, datasets 5.2.0 | tokenizers 0.23.3, num2words 0.5.14 |

Use an existing local LeRobot `pretrained_model` folder containing the full `model.safetensors`, configuration, preprocessing and postprocessing JSON, and saved normalizer tensors. The SmolVLA folder must also contain its tokenizer. The reference checkpoints are ACT V3 at 60,000 updates and SmolVLA V3 at 20,000 updates. File names and SHA-256 fingerprints are in [projection.json](../examples/observations/projection.json).

For SmolVLA, provide the root of an existing Hugging Face Hub cache containing `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`. The tested cache resolved revision `4cde9d208e19519c36917aa170fffc7e381aa0ad`. Keep its `refs` and `snapshots` directories intact. ACT loads its backbone from the trained checkpoint. The tool sets offline flags before importing model libraries. It does not fetch missing assets.

## Run from the repository root

Set the environment variables in these examples to your own local directories. Run each command after activating the matching environment.

```bash
python3 -B tools/project_policy.py act --checkpoint "$ACT_V3_DIR" --check > act-scores.json
```

```bash
python3 -B tools/project_policy.py smol --checkpoint "$SMOL_V3_DIR" \
  --hub-cache "$HF_HUB_CACHE" --check > smol-scores.json
```

The default checks checkpoint and processor fingerprints. `--check` additionally compares the fresh projections to [direction.json](../data/direction.json) after all predictions finish. It accepts a maximum absolute difference of 0.0001 to accommodate small differences across CUDA builds. Diagnostics go to standard error. On the reference machine all 16 ACT and 96 SmolVLA scores matched at the published six decimal places.

For a different trusted local checkpoint with the same dimensions, camera mapping and language encoding, use `--exploratory` in place of `--check`. This skips the checkpoint fingerprint match and marks the output as unverified. The calibration still belongs to the reference model. Such scores cannot be used as a replication or a validated direction metric for the substitute model.

## Inputs and calculation

1. [starts.json](../examples/observations/starts.json) pairs each [overhead PNG](../examples/frames/) with a [wrist PNG](../examples/observations/) and seven observed motor angles in degrees. Both policies use the same eight starts from the guided SmolVLA runs, one per ID from C01 to C08. Coordinates are in the recorded motor-state convention. These are isolated observations, with no sequence of motor commands.
2. The program verifies both file hashes and the observed color order. It runs the front-view transform twice on independent copies, once per color. In both branches the other cube is hidden. Orange is normalized to blue. The wrist image and initial state stay unchanged. SmolVLA receives the same blue-cube instruction in both branches. ACT has no language input.
3. The policy and preprocessing states reset for each prediction. ACT generates one 100-step chunk. SmolVLA generates one 50-step chunk per random seed, with matched noise across both targets for each seed. The six seeds are 1103, 2207, 3301, 4409, 5501 and 6607.
4. Take only the final 20 steps and first six rotary axes of the first postprocessed chunk, in time-major order. The gripper is excluded. The original left and right reference means, L and R, came from separate zero-degree single-blue-cube starts, four per side. For each policy, predictions were averaged over seeds before averaging over reference scenes. The provided coefficients store the equivalent affine projection, with no absolute reference trajectory.

```text
w = (R - L) / sum((R - L)^2)
b = -sum(L * w)
direction(X) = sum(X * w) + b
```

A score of 0 corresponds to the left mean and 1 to the right mean. Values can fall outside this interval. Average seed scores within each scene first. A strict change of side requires the left-selected mean to be below 0.5 and the right-selected mean above 0.5. The eight paired starts yield 8/8 such changes for ACT and 2/8 for SmolVLA. Both models shift rightward on 8/8 starts. A scalar projection does not establish contact, placement, or generalization to new camera geometry.

The default replay reproduces only the eight paired starts in `matched_starts`. The 35-scene historical analysis and leave-one-out calibration records are included as archived scores. Their original observation sets are outside this release.

## Separate distractor removal, target appearance and task wording

With `--appearance`, all eight observations use the physical orange cube as the reference, regardless of which cube the operator originally requested. Orange is on the left in C01, C02, C07 and C08 and on the right in the other four. Each observation keeps the same wrist image, joint state and noise samples across conditions. No object is moved or resized. Run the corresponding command in each policy environment.

```bash
python3 -B tools/project_policy.py act --checkpoint "$ACT_V3_DIR" \
  --appearance --check > act-appearance.json
python3 -B tools/project_policy.py smol --checkpoint "$SMOL_V3_DIR" \
  --hub-cache "$HF_HUB_CACHE" --appearance --check > smol-appearance.json
```

Here `--check` compares all 24 ACT or 288 SmolVLA scores with [appearance.json](../data/appearance.json) at the same absolute tolerance of 0.0001. The file groups each policy's `rows` by start. Each row has three overhead conditions.

| Key | Overhead image |
|---|---|
| `raw` | The original two-cube view. |
| `hidden` | Remove the blue distractor and its local shadow using the original mask. Keep the orange target unmodified. |
| `normalized` | Apply the same removal, then transfer the target's appearance to blue using the original color and shading transform. |

The program checks that the target's detected pixels remain unchanged in `hidden`, that the removal and recoloring edits affect disjoint pixels, and that `normalized` matches the normal orange-target first frame pixel for pixel. ACT has one score per view under `none`, with no language tokens. SmolVLA has six scores under each of `blue` and `orange`. Only the color word in the policy task changes. The same six noise samples are reused across all conditions.

Average the scores per start and cue before counting sides. Let the mean be `p`. The signed margin toward the original orange site is `0.5 - p` for left orange and `p - 0.5` for right orange. Count strictly positive margins. Subtract the two margins within each start before averaging an intervention's effect. The following table gives the number on the orange side and the mean signed margin across the eight starts.

| Policy and cue | Raw | Hidden | Normalized |
|---|---:|---:|---:|
| ACT, no cue | 3/8 · −0.1274 | 8/8 · +0.5928 | 8/8 · +0.5930 |
| SmolVLA, blue | 4/8 · −0.0125 | 4/8 · +0.2233 | 5/8 · +0.2846 |
| SmolVLA, orange | 4/8 · −0.0144 | 4/8 · +0.2087 | 5/8 · +0.2642 |

On raw views, SmolVLA's first chunk projects to the right in all eight starts under either cue. The blue cube is only on the right in four. Switching the word alone changes no side classifications in the 24 matched view/start comparisons. For ACT, removing the distractor suffices to put the mean on the orange side in every start. Recoloring shifts its scores rightward on both layouts, so those signed effects largely cancel. These comparisons do not isolate shape recognition. They keep shape fixed and evaluate only the initial direction, before any feedback or grasp.

## Recheck both Astra prompts

[benchmark_selector.py](benchmark_selector.py) uses only the standard library and the repository's text planner. Its default mode reads [the archived Astra replies](../data/astra.json), checks the two original Chinese prompt fingerprints and the eight public inputs per version, and scores the decisions locally. It reads no camera images and never loads a motion policy.

```bash
python3 -B tools/benchmark_selector.py
python3 -B tools/benchmark_selector.py --version v2
```

`v1` is the original prompt. `v2` explicitly describes the two lower-row positions. Both versions requested `gpt-6.3-astra` in this separate text experiment. The physical runs requested `gpt-6.1-terra`. The archive preserves the model identifier sent to the CLI. It does not establish the provider's internal model revision.

### Optional network run

**The next command submits 16 new requests through an authenticated Codex CLI. This may incur charges or consume account quota.** Access to the requested model is required. Select just one version with `--version v1` or `--version v2` for eight requests.

```bash
python3 -B tools/benchmark_selector.py --live --version both --output astra-new.json
```

Live mode requires both `--live` and a new output path in an existing directory. The tool reserves the file before sending any request and refuses to overwrite prior results. It sends the original Chinese instruction and observed left-to-right color list with the selected prompt. Case IDs, answer keys, images, actions and outcomes stay local. Prompt order alternates across cases when both versions run. The planner limits each request to 25 seconds. The script does not retry, switch models or substitute the rule's answer.

The result file contains the requested model, prompt digest, public inputs, decision and elapsed time for each request. Errors produce a generic `no_valid_decision` record and count as misses. Misses remain in the timing and accuracy denominators. A keyboard interruption leaves an incomplete file with the finished prefix. The new file is kept separate from the archived benchmark. Subsequent outputs can vary even on identical prompts.
