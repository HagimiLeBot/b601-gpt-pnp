# Does a blue-only training set explain the result?

All three completed SmolVLA placements were blue. Four orange requests failed. Those observations motivate a test of color dependence. In C06, SmolVLA released blue. The selected ACT execution ended manually without a confirmed transfer. A failed transfer on its own cannot identify the cause.

## What was learned from the demonstrations?

Our [V3 training recipe](https://github.com/HagimiLeBot/b601-il-vla-pnp/blob/main/docs/training.md) split 80 single-blue demonstrations into 64 training and 16 validation episodes. There was no scene in which a word change required switching between two available cubes. A model could follow the only object, a familiar blue region or a learned spatial regularity and still fit those examples. This is an identification problem in imitation learning. [de Haan, Jayaraman & Levine (2019)](https://arxiv.org/abs/1905.11979) demonstrate why passive demonstrations can admit several predictive explanations.

[Zhao et al. (2023)](https://arxiv.org/abs/2304.13705) describe ACT's joint prediction of action sequences. Our ACT V3 consumes two images and a seven-dimensional state. It receives no language. [Shukor et al. (2025), section 3.1](https://arxiv.org/html/2506.01844v1) describe SmolVLA's multimodal input and flow-matching action expert. In the local V3 recipe, the vision-language backbone stayed frozen while the action expert and projection layers were optimized. A pretrained representation may distinguish two colors even when the action predictor has had little reason to respond to a color word.

## Three interventions on the same eight observations

The [appearance viewer](appearance.html) and [raw measurements](../data/appearance.json) track the site originally occupied by **orange**, regardless of the physical request. Four orange sites were on each side. The matched inputs use the same wrist view, state, camera viewpoint and starting pose. The blue task and orange task differ by a single word. ACT receives no text. The image manipulation checks preserve target pixels during removal and keep removal and recoloring changes disjoint.

| Policy | Overhead view | Task word | Right side | Original orange side | Mean signed margin |
|---|---|---|---:|---:|---:|
| ACT | Both | None | 1/8 | 3/8 | −0.127 |
| ACT | Hide blue | None | 4/8 | 8/8 | +0.593 |
| ACT | Hide and recolor | None | 4/8 | 8/8 | +0.593 |
| SmolVLA | Both | Blue | 8/8 | 4/8 | −0.012 |
| SmolVLA | Both | Orange | 8/8 | 4/8 | −0.014 |
| SmolVLA | Hide blue | Blue | 8/8 | 4/8 | +0.223 |
| SmolVLA | Hide blue | Orange | 8/8 | 4/8 | +0.209 |
| SmolVLA | Hide and recolor | Blue | 7/8 | 5/8 | +0.285 |
| SmolVLA | Hide and recolor | Orange | 7/8 | 5/8 | +0.264 |

For each policy we projected the last 20 steps of the first predicted chunk, excluding the gripper, onto a left–right axis calibrated on eight separate single-cube observations. See the [projection definition and seeds](../tools/README.md). A score above 0.5 is on the right. The signed margin is `z − 0.5` for orange on the right and `0.5 − z` for orange on the left. Positive means toward orange. It has no distance units. The six matched SmolVLA draws are averaged before deciding a side. The eight starts are the sampling units. The 312 scores share images and seeds. There are only eight scenes.

1. **Distractor removal.** The mean margin moved toward orange on every ACT start. Orange-side decisions rose from three to eight. The original orange cube stayed orange. SmolVLA also moved toward orange on all eight starts at either fixed task word, though none crossed the side boundary in this step.
2. **Recoloring.** ACT kept all eight side choices. Its continuous scores changed, and averaging the opposite site effects hides that movement. SmolVLA shifted one additional left-orange start, C01, across the boundary. Changing the target's appearance also changes contrast and shading. This is a test of the project's transform.
3. **Instruction wording.** SmolVLA's scores changed numerically, but changing only the task word flipped the mean side on 0/24 paired comparisons. With two unedited cubes it projected to the right on all eight starts for either word. That pattern is compatible with a positional tendency in the early trajectory. The projection can also reflect the short 50-step horizon or the calibration. ACT uses 100 steps.

## What the literature helps distinguish

- [Emukpere, Deffayet & Renders (2026), Table 3](https://arxiv.org/html/2602.24143v1) evaluated SmolVLA on held-out object–region pairings in simulation. Grasping any object occurred in 31% of those trials, with 0% ending in the requested grasp. The task separates manipulation skill from instruction grounding. Its results cannot be transferred numerically to this robot.
- [Fang et al. (2026), section IV](https://arxiv.org/html/2602.17659v1) studied how familiar scenes can dominate a changed instruction in other VLAs. This motivates changing one cue while fixing the rest. It does not identify the internal cause in our checkpoint.
- [Chavan et al. (2026), section IV](https://arxiv.org/html/2609.05376v1) independently varied color and shape similarity in an ACT study. In their evaluated tasks, object competitors sharing color were particularly disruptive during picking. Receptacle shape mattered more during placement. Our two cubes have the same basic contour, so this project never isolated shape from location, size, texture and contrast.

These three comparisons use the cited preprints. Their robots, tasks, training sets and metrics differ. The strongest evidence for this particular setup comes from the paired interventions above.

## Follow the movement beyond the first chunk

In C05, the left-blue branch of SmolVLA scored 0.589, yet the arm placed the blue cube. In C06 the orange branch scored 1.064 on the right. During real execution the overhead view returned to raw at frame 101. The next policy call at 150 used the orange token. The gripper held blue by frame 457. See the [recorded sequence](method.md) and [chunk log](../data/chunks.json). Early direction, color held and placement are different observations.

A stronger follow-up would keep the allowed number of attempts, success criteria, weights and controller timing fixed. Randomize same-color objects across sites, alternate distractor presence, and separately vary shape at fixed color, projected area and center. Check target choice at approach, closure, release and final placement. This would test whether the first-chunk behavior survives occlusion and policy re-prediction. No new training demonstrations are required to perform that evaluation.
