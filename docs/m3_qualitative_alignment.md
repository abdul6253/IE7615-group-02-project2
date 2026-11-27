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

## Baseline observations

The initial visual screen covers the 15 held-out prompts and two seeds per prompt in `m2_generation/A_baseline_gallery.png` (30 images total). It is a qualitative first pass, not a double-blind or multi-reviewer score. Broad subjects and scene types are often recognizable, while counts, attributes, and relations vary by seed:

- Stronger matches: the dog-in-grass, dog-in-water, biking-in-woods, snowy-road, and blue-roller-coaster prompts preserve their main subject or action across both seeds.
- Variable details: soccer uniform number and player roles, poolside people, and the number of cyclists are not consistently preserved.
- Clear misses: the campsite prompt often omits the boy entering the water; the family-at-Christmas-tree prompt varies the group composition; and the children-in-front-of-a-wall prompt visibly undercounts the requested six children.
- Object and style drift: the party scene conveys dancing and glow sticks but not the table consistently, with one seed strongly oversaturated; the farm/truck prompt changes the people, vehicle, and animal relationships across seeds.
- General pattern: images are usually plausible at the scene level, but exact counts, small attributes, and spatial relations are weaker than broad semantic alignment.

These observations should be independently checked and scored by at least two team members before the final report. They are not a substitute for the rubric ratings below.

## Milestone 3 review matrix

| Prompt ID | Prompt focus                           | Initial visual finding across two seeds                                          | Follow-up focus          |
| --------- | -------------------------------------- | -------------------------------------------------------------------------------- | ------------------------ |
| 0         | Tan dog running in grass               | Dog and grassy setting preserved; background blur is not strong.                 | Motion / blur            |
| 1         | Golden dog chest-deep in water         | Dog and water clear; apparent water depth varies.                                | Depth / attributes       |
| 2         | Number-ten soccer player and watcher   | Soccer action and ball present; jersey number and roles vary.                    | Number / roles           |
| 3         | Bike jump in leafless woods            | Rider, bicycle, and wooded setting preserved.                                    | Pose / anatomy           |
| 4         | Poolside people and swimmer            | Pool scene preserved; people and image treatment vary.                           | Count / attributes       |
| 5         | Boy entering water, tents, hills       | Tents and hills appear, but the boy entering water is missing or unclear.        | Required action          |
| 6         | Five cyclists and roadside watcher     | Cycling and street context present; count and watcher role are unclear.          | Count / relations        |
| 7         | Winter road, people, two dogs          | Snowy road and dogs recognizable; exact grouping varies.                         | Count / colors           |
| 8         | Couple and child by Christmas tree     | Tree and family scene present; requested group composition varies.               | Count / relations        |
| 9         | Three differently colored dogs playing | Dogs playing present; count and color correspondence vary.                       | Count / colors           |
| 10        | Rave, table, glow sticks               | Dancing and glow sticks present; table inconsistent and one image oversaturated. | Objects / visual quality |
| 11        | Three women, man, beer pitcher         | Table and drinks present; requested people and composition vary.                 | Count / attributes       |
| 12        | People on blue roller coaster          | Blue coaster and riders clearly preserved in both images.                        | Count / detail           |
| 13        | Six children in front of wall          | Group and wall present, but both images visibly show fewer than six children.    | Exact count              |
| 14        | Man working by farm truck and animals  | Farm/truck context present; worker and animal relations change by seed.          | Relations / objects      |

## Interpretation notes

A high CLIP score is not sufficient evidence of exact alignment. The qualitative review should identify omitted objects, wrong object counts, incorrect attributes, broken anatomy, and contradictory spatial relations. Low-quality images should be reported even if CLIP similarity is high.
