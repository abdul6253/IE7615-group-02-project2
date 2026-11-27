# Milestone 3 — Qualitative Prompt-to-Image Alignment Analysis

## Evaluation protocol

For the held-out test prompts, compare one generated image with its caption using this rubric:

| Criterion        | 2 — fully aligned                             | 1 — partially aligned                  | 0 — missing or wrong                  |
| ---------------- | --------------------------------------------- | -------------------------------------- | ------------------------------------- |
| Main subject     | Primary subject is clear and recognizable     | Subject is recognizable with one issue | Subject is missing or misidentified   |
| Object count     | Counts and people are accurate                | Minor count discrepancy                | Major count discrepancy               |
| Attributes       | Color, clothing, position, and activity match | One or two attributes differ           | Attributes are strongly incorrect     |
| Spatial relation | Main relations and scene layout match         | Relation is ambiguous                  | Relation is reversed or absent        |
| Visual quality   | Natural proportions and coherent details      | Distortions are noticeable but local   | Global distortion or incoherent scene |

Record the seed and settings with every sample. Keep seeds fixed when comparing guidance, sampler, steps, schedule, pretrained weights, and LoRA. Do not modify captions after seeing the results.

## Curated baseline cases

The baseline gallery contains 15 held-out captions, each rendered with two seeds (30 images total) using PNDM, 30 steps, guidance 7.5, and the scaled-linear schedule. The seven cases below were selected after reviewing the gallery to represent consistent matches, semantic failures, count sensitivity, and a CLIP-versus-visual-quality disagreement. CLIP values are the saved per-image scores × 100 in `m2_generation/results.csv`; means are across the two seeds. Visual judgments are a single-reviewer screening, not an independent or blinded panel.

- **Strong match, prompt 1:** “A dog with golden fur is chest deep in water.” Seeds 43 / 1043 score 29.64 / 31.79 (mean 30.72). Both images clearly show a golden dog immersed in water; the main subject and setting survive the seed change. [Seed 43](../m2_generation/images/baseline/base_01_seed43.jpg) · [Seed 1043](../m2_generation/images/baseline/base_01_seed1043.jpg)
- **Strong scene match, prompt 3:** “A person jumping their bike in the woods in front of trees with no leaves.” Seeds 45 / 1045 score 25.78 / 24.38 (mean 25.08). Both show a cyclist and bicycle in a wooded setting. The jump/action is more convincing in one seed than the other, so the broad scene aligns better than the precise pose. [Seed 45](../m2_generation/images/baseline/base_03_seed45.jpg) · [Seed 1045](../m2_generation/images/baseline/base_03_seed1045.jpg)
- **Strong match, prompt 12:** “A group of people ride a blue roller coaster on its way down from a turn.” Seeds 54 / 1054 score 31.29 / 30.47 (mean 30.88). Both preserve the blue coaster, riders, and descending track; exact passenger count and fine details are not reliable. [Seed 54](../m2_generation/images/baseline/base_12_seed54.jpg) · [Seed 1054](../m2_generation/images/baseline/base_12_seed1054.jpg)
- **Action omission, prompt 5:** “Boy heads into water big tents and hills in background in rural area.” Seeds 47 / 1047 score 22.67 / 26.37 (mean 24.52). Seed 47 depicts tents and hills but omits the boy and water; seed 1047 includes a child by a tent and lake, but not clearly entering the water. The salient background is easier than the requested action. [Seed 47](../m2_generation/images/baseline/base_05_seed47.jpg) · [Seed 1047](../m2_generation/images/baseline/base_05_seed1047.jpg)
- **Count / relation ambiguity, prompt 6:** “Five people on bikes in traffic with man watching from the side of the road.” Seeds 48 / 1048 score 24.11 / 25.00 (mean 24.56). Both render a street with cyclists, but the exact five-person count is difficult to verify and neither clearly establishes a separate stationary watcher. [Seed 48](../m2_generation/images/baseline/base_06_seed48.jpg) · [Seed 1048](../m2_generation/images/baseline/base_06_seed1048.jpg)
- **Count instability, prompt 13:** “A group of six children stands smiling and laughing in front of a wall.” Seeds 55 / 1055 score 23.69 / 27.49 (mean 25.59). Both convey children smiling in front of a wall; one appears to show about six, while the other has fewer clearly visible children and cropped figures. The requested count is not stable. The higher-scoring seed does not guarantee a correct count. [Seed 55](../m2_generation/images/baseline/base_13_seed55.jpg) · [Seed 1055](../m2_generation/images/baseline/base_13_seed1055.jpg)
- **CLIP / quality disagreement, prompt 10:** “Party goers at a rave dancing by a table with glow sticks on it.” Seeds 52 / 1052 score 30.80 / 27.88 (mean 29.34). Both communicate a rave, people, and glow sticks, but seed 1052 is strongly oversaturated with visibly degraded facial/detail quality. CLIP rewards the scene semantics without adequately penalizing the visual defect. [Seed 52](../m2_generation/images/baseline/base_10_seed52.jpg) · [Seed 1052](../m2_generation/images/baseline/base_10_seed1052.jpg)

## Category-level findings

| Curated category                                 | Prompt IDs (two seeds each) | Mean CLIP × 100 | Observed pattern                                                                                        |
| ------------------------------------------------ | --------------------------- | --------------: | ------------------------------------------------------------------------------------------------------- |
| Focal subject with a recognizable setting/action | 1, 3, 12                    |           28.89 | Dog/water and coaster/riders are clear; the bicycle scene is recognizable, though its jump pose varies. |
| Fine-grained action, count, or role constraints  | 5, 6, 13                    |           24.89 | Background nouns survive more often than the requested action, exact count, or separate watcher.        |
| Party semantics with visual-quality drift        | 10                          |           29.34 | Rave and glow-stick semantics score well, but one seed is strongly oversaturated and visually degraded. |

The first two means are descriptive averages over three deliberately curated prompts per category (six images each), not a random sample or statistical test. The roughly four-point gap suggests that these constraint-heavy examples are harder for this baseline, but does not establish a general category effect. Prompt 10 is kept separate because it demonstrates a different failure: CLIP recognizes the scene despite weak visual quality.

Across the cases, a recurring failure pattern is **salient-noun preservation with relation/detail loss**: the model produces the expected setting and principal objects, but may omit an action (prompt 5), fail to separate a watcher from cyclists (prompt 6), vary a requested count across seeds (prompt 13), or render the right topic with poor color/detail quality (prompt 10). Seed changes can alter these details without changing the broad scene. Multiple animals and people also expose count/color uncertainty (prompts 7, 9, and 11). CLIP is useful for broad image-caption correspondence, but its high scores do not certify counts, relations, exact actions, or visual fidelity. Independent scoring by at least two reviewers remains necessary for a final human-evaluation result.

## Milestone 3 review matrix

| Prompt ID | Prompt focus                           | Initial visual finding across two seeds                                                     | Follow-up focus          |
| --------- | -------------------------------------- | ------------------------------------------------------------------------------------------- | ------------------------ |
| 0         | Tan dog running in grass               | Dog and grassy setting preserved; background blur is not strong.                            | Motion / blur            |
| 1         | Golden dog chest-deep in water         | Dog and water clear; apparent water depth varies.                                           | Depth / attributes       |
| 2         | Number-ten soccer player and watcher   | Soccer action and ball present; jersey number and roles vary.                               | Number / roles           |
| 3         | Bike jump in leafless woods            | Rider, bicycle, and wooded setting preserved.                                               | Pose / anatomy           |
| 4         | Poolside people and swimmer            | Pool scene preserved; people and image treatment vary.                                      | Count / attributes       |
| 5         | Boy entering water, tents, hills       | Tents and hills appear, but the boy entering water is missing or unclear.                   | Required action          |
| 6         | Five cyclists and roadside watcher     | Cycling and street context present; count and watcher role are unclear.                     | Count / relations        |
| 7         | Winter road, people, two dogs          | Snowy road and dogs recognizable; exact grouping varies.                                    | Count / colors           |
| 8         | Couple and child by Christmas tree     | Tree and family scene present; requested group composition varies.                          | Count / relations        |
| 9         | Three differently colored dogs playing | Dogs playing present; count and color correspondence vary.                                  | Count / colors           |
| 10        | Rave, table, glow sticks               | Dancing and glow sticks present; table inconsistent and one image oversaturated.            | Objects / visual quality |
| 11        | Three women, man, beer pitcher         | Table and drinks present; requested people and composition vary.                            | Count / attributes       |
| 12        | People on blue roller coaster          | Blue coaster and riders clearly preserved in both images.                                   | Count / detail           |
| 13        | Six children in front of wall          | Group and wall are present; the visible count varies between seeds and is not reliably six. | Exact count              |
| 14        | Man working by farm truck and animals  | Farm/truck context present; worker and animal relations change by seed.                     | Relations / objects      |

## Interpretation notes

A high CLIP score is not sufficient evidence of exact alignment. The qualitative review should identify omitted objects, wrong object counts, incorrect attributes, broken anatomy, and contradictory spatial relations. Low-quality images should be reported even if CLIP similarity is high.
