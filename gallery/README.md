# Generated results gallery (35 examples)

Curated prompt → image examples from our pipeline (CLIP text encoder → our own `prompt_embeds` conditioning → Stable Diffusion 1.5). Every image can be re-created from its prompt, settings and seed. The same gallery as a PDF: [`docs/Project2_Final_Gallery.pdf`](../docs/Project2_Final_Gallery.pdf). All rows: [`gallery.csv`](gallery.csv).

Examples G01–G24 use the 200 held-out test captions from Milestone 3 (seed = 42 + k, images in `m3_evaluation/generated/`). Examples from G25 use new prompts from the demo notebook `notebooks/07_demo.ipynb` (seed = 1000 + i).

Real Flickr30k photos are not included in the gallery.

## 1. Strong successes

### G01. Every detail of a long caption

**Prompt:** *A woman in a headscarf uses a telescope to look out over the city and bay*

<img src="images/G01_B.jpg" width="256">

- `G01_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 43, CLIP encoder, CLIP score 36.0

The headscarf, the telescope, the city and the bay are all there. A rare case where every part of a long caption is drawn.

### G02. Clear subject with one attribute

**Prompt:** *A street vendor with a green apron smiles behind his food cart*

<img src="images/G02_B.jpg" width="256">

- `G02_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 49, CLIP encoder, CLIP score 33.5

The green apron, the smile and the food cart are right. One person with one clear attribute is the easiest kind of prompt.

### G03. Action in a small setting

**Prompt:** *An elderly woman rolls out and bakes flat breads in a small kitchen corner*

<img src="images/G03_B.jpg" width="256">

- `G03_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 149, CLIP encoder, CLIP score 34.6

An elderly woman, flat bread and a small kitchen corner. The action (baking) is clear and the setting is believable.

### G04. Higher CLIP score than the real photo

**Prompt:** *A dog with golden fur is chest deep in water*

<img src="images/G04_B.jpg" width="256">

- `G04_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 241, CLIP encoder, CLIP score 32.8

CLIP 32.8, against 21.7 for the real photo of the same caption. Stable Diffusion draws exactly what the caption says; the real photo shows more than the caption describes.

### G05. A whole scene with depth

**Prompt:** *A little girl is walking down a path lined with large trees*

<img src="images/G05_B.jpg" width="256">

- `G05_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 185, CLIP encoder, CLIP score 32.1

A small girl on a path lined with big trees, with good depth and lighting. Scene layout is a strength of the model.

### G06. Correct image, only an average score

**Prompt:** *A motorcyclist speeding along a road on a green Kawasaki sport motorcycle*

<img src="images/G06_B.jpg" width="256">

- `G06_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 135, CLIP encoder, CLIP score 27.3

A green sport motorcycle at speed, as asked. The CLIP score is only 27.3 (about average), even though the image is right: the CLIP score is useful but not a perfect judge.

## 2. Partial successes

### G07. Highest CLIP score, but the count is wrong

**Prompt:** *Three little girls standing in a living room each holding a baseball and wearing a pink glove*

<img src="images/G07_B.jpg" width="256">

- `G07_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 153, CLIP encoder, CLIP score 41.8

The highest CLIP score of all 200 test images (41.8). But only two girls are clearly visible instead of three, and the "baseballs" are pink and far too big. A high score does not mean every detail is right.

### G08. Six balls become two

**Prompt:** *A man in a gray shirt juggles six black and white balls*

<img src="images/G08_B.jpg" width="256">

- `G08_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 178, CLIP encoder, CLIP score 32.9

The man and the gray shirt are right, but he holds two balls, not six, and his face is cut off. Counts above three almost always fail.

### G09. Four dogs become three

**Prompt:** *The man is in the field with four dogs who are running*

<img src="images/G09_B.jpg" width="256">

- `G09_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 165, CLIP encoder, CLIP score 27.9

The field, the man and the running dogs are right, but there are three dogs, not four.

### G10. Written text becomes nonsense

**Prompt:** *A woman wearing a white jacket walks past a billboard that is advertising hamburgers*

<img src="images/G10_B.jpg" width="256">

- `G10_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 164, CLIP encoder, CLIP score 32.3

The woman, the white jacket and the hamburger billboard are right, but the billboard words are made-up letters ("HAMEN WIGES"). The model cannot spell.

### G11. The number is missing

**Prompt:** *A white greyhound dog wearing the number eight is running on a track*

<img src="images/G11_B.jpg" width="256">

- `G11_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 175, CLIP encoder, CLIP score 32.3

A white greyhound on a running track, but no number eight anywhere, and the dog is cut off at the edge of the image.

### G12. The second object is missing

**Prompt:** *A golden dog passes a blue ball to another golden dog on the beach*

<img src="images/G12_B.jpg" width="256">

- `G12_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 146, CLIP encoder, CLIP score 28.1

Two golden dogs on a beach, but there is no blue ball and no passing. The main subject wins; the small object is dropped.

## 3. Characteristic failures

### G13. The main action is lost

**Prompt:** *A little boy in a red striped shirt about to head a soccer ball*

<img src="images/G13_B.jpg" width="256">

- `G13_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 204, CLIP encoder, CLIP score 18.5

The boy in a red striped shirt is right, but he is seen from behind and there is no soccer ball. This is the lowest CLIP score of the set (18.5).

### G14. Colours on the wrong clothes

**Prompt:** *A man in a blue shirt black jacket and glasses smiling with his arms crossed*

<img src="images/G14_B.jpg" width="256">

- `G14_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 57, CLIP encoder, CLIP score 19.6

"A blue shirt, black jacket" becomes a blue jacket over a light shirt, and the arms are not crossed. The model mixes up which colour belongs to which piece of clothing (attribute binding).

### G15. Missing clothing, missing object, extra animal

**Prompt:** *A dog wearing a t-shirt is standing on the ground in front of a lawn chair*

<img src="images/G15_B.jpg" width="256">

- `G15_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 68, CLIP encoder, CLIP score 20.1

The dog wears no t-shirt, there is no lawn chair, and a second dog appears. Three mistakes in one image.

### G16. Objects in a group scene

**Prompt:** *A group of people are standing near microphones and singing from papers*

<img src="images/G16_B.jpg" width="256">

- `G16_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 89, CLIP encoder, CLIP score 20.7

The crowd is right, but there are no microphones, no papers and nobody is singing. In busy scenes, small objects are lost.

### G17. Hands

**Prompt:** *A child is smiling whilst he is has his hands clasped in front of him*

<img src="images/G17_B.jpg" width="256">

- `G17_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 109, CLIP encoder, CLIP score 20.8

A smiling child, but the hands are not clasped and the legs look wrong. Hands and limbs are a known weakness of Stable Diffusion 1.5.

### G18. Gestures between people

**Prompt:** *A woman holding a little girls hand is pointing to something trying to show her*

<img src="images/G18_B.jpg" width="256">

- `G18_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 210, CLIP encoder, CLIP score 21.4

The woman holds the girl's hand, but nobody points and the woman is cut out of the frame. Interaction between people is hard.

## 4. Edge cases and limits of the metric

### G19. The metric misses a correct image

**Prompt:** *A little girl in a purple plaid dress is lying on the floor crying*

<img src="images/G19_B.jpg" width="256">

- `G19_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 122, CLIP encoder, CLIP score 21.8

A girl in a purple plaid dress, lying on the floor and crying: the image matches the caption, but its CLIP score is low (21.8, against 26.2 for the real photo). This is why we also check images by eye.

### G20. Faces and costumes

**Prompt:** *A clown in a black and white striped shirts is entertaining a young girl*

<img src="images/G20_B.jpg" width="256">

- `G20_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 183, CLIP encoder, CLIP score 32.9

The striped shirts and the clown are there, but the clown's face is distorted and frightening, not entertaining. Faces in unusual make-up are often deformed, and the CLIP score (32.9) does not notice.

## 5. Effect of the settings (same caption, same seed)

### G21. Guidance 3 → 7.5 → 12

**Prompt:** *Four women dressed in long colorful skirts and winter clothes are dancing on the street*

<img src="images/G21_C.jpg" width="220"> <img src="images/G21_B.jpg" width="220"> <img src="images/G21_D.jpg" width="220">

- `G21_C.jpg`: DPM-Solver++, 20 steps, guidance 3, seed 92, CLIP encoder, CLIP score 30.6
- `G21_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 92, CLIP encoder, CLIP score 34.6
- `G21_D.jpg`: DPM-Solver++, 20 steps, guidance 12, seed 92, CLIP encoder, CLIP score 37.2

Higher guidance follows the caption more (CLIP 30.6 → 34.6 → 37.2): the long colourful skirts become clearer. At guidance 12 the colours are stronger and harsher. Guidance 7.5 and 12 keep the same layout; at guidance 3 the image drifts further from the caption and even the scene changes.

### G22. Sampler and steps: same picture, less time

**Prompt:** *A young girl wearing a colorful outfit dancing down the street in a performance*

<img src="images/G22_A.jpg" width="220"> <img src="images/G22_B.jpg" width="220"> <img src="images/G22_E.jpg" width="220">

- `G22_A.jpg`: PNDM, 30 steps, guidance 7.5, seed 199, CLIP encoder, CLIP score 31.5
- `G22_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 199, CLIP encoder, CLIP score 33.2
- `G22_E.jpg`: DPM-Solver++, 10 steps, guidance 7.5, seed 199, CLIP encoder, CLIP score 34.1

PNDM 30 steps (4.85 s), DPM-Solver++ 20 steps (3.24 s) and 10 steps (1.78 s) give almost the same picture. This is why we recommend DPM-Solver++ 20 steps.

### G23. CLIP encoder vs BERT + adapter

**Prompt:** *A dog with golden fur is chest deep in water*

<img src="images/G23_B.jpg" width="220"> <img src="images/G23_F.jpg" width="220">

- `G23_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 241, CLIP encoder, CLIP score 32.8
- `G23_F.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 241, BERT + adapter encoder, CLIP score 22.7

With CLIP (left) the dog is chest deep in water. With BERT + adapter (right) the dog sits next to the water (CLIP 32.8 → 22.7). The adapter keeps the main words (dog, golden, water) but loses the relation.

### G24. CLIP encoder vs BERT + adapter (2)

**Prompt:** *Two women and a bearded man being served a green soup at a dining table*

<img src="images/G24_B.jpg" width="220"> <img src="images/G24_F.jpg" width="220">

- `G24_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 102, CLIP encoder, CLIP score 34.8
- `G24_F.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 102, BERT + adapter encoder, CLIP score 27.9

CLIP (left) draws the green soup being served. BERT + adapter (right) keeps "green food at a table" but turns the soup into a salad (CLIP 34.8 → 27.9).

## 6. New prompts from the demo

### G25. New prompt, full success

**Prompt:** *a little girl in a yellow raincoat jumping in a puddle*

<img src="images/G25_B.jpg" width="256">

- `G25_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 1003, CLIP encoder, CLIP score 28.1

The yellow raincoat, the little girl, the jump and the puddle are all right. Simple, common scenes work on new prompts too.

### G26. The small object is missing

**Prompt:** *a golden retriever catching a frisbee on a sunny beach*

<img src="images/G26_B.jpg" width="256">

- `G26_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 1000, CLIP encoder, CLIP score 28.3

A golden retriever running on a sunny beach, but there is no frisbee. Same pattern as G12: the main subject wins, the small object is dropped.

### G27. Three apples become two

**Prompt:** *three red apples on a white table*

<img src="images/G27_B.jpg" width="256">

- `G27_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 1005, CLIP encoder, CLIP score 23.1

Two big red apples instead of three. Even small numbers are unreliable.

### G28. Five children become four

**Prompt:** *five children sitting on a bench*

<img src="images/G28_B.jpg" width="256">

- `G28_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 1006, CLIP encoder, CLIP score 25.4

Four children on the bench. Counts above three are almost never right.

### G29. A short number works, words do not

**Prompt:** *a basketball player wearing a jersey with the number 23*

<img src="images/G29_B.jpg" width="256">

- `G29_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 1008, CLIP encoder, CLIP score 23.2

Both players wear a clear "23", so a short, common number can work. But there are two players instead of one, and the letters above the number are not real words.

### G30. Words become nonsense

**Prompt:** *a birthday cake with the words HAPPY BIRTHDAY*

<img src="images/G30_B.jpg" width="256">

- `G30_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 1010, CLIP encoder, CLIP score 26.1

The cake is right, but "HAPPY BIRTHDAY" becomes made-up letters ("HARPI ... BKDDIY"). Stable Diffusion 1.5 cannot spell words longer than a few letters.

### G31. Negation fails: "without a hat"

**Prompt:** *a man without a hat standing in the rain*

<img src="images/G31_B.jpg" width="256">

- `G31_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 1012, CLIP encoder, CLIP score 26.2

The man wears a hat. The word "hat" pushes the image toward a hat, and the word "without" is ignored.

### G32. Negation works when the scene agrees

**Prompt:** *an empty street with no cars*

<img src="images/G32_B.jpg" width="256">

- `G32_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 1011, CLIP encoder, CLIP score 25.9

An empty street with no cars: this works, because "empty street" already says the same thing. Negation only works when the rest of the prompt supports it.

### G33. Two objects: one is lost

**Prompt:** *a red cube on top of a blue ball*

<img src="images/G33_B.jpg" width="256">

- `G33_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 1014, CLIP encoder, CLIP score 28.9

A red cube on grass, but no blue ball under it. Placing one object on top of another is hard.

### G34. Colours on the wrong person

**Prompt:** *a woman in a green dress and a man in a red shirt dancing*

<img src="images/G34_B.jpg" width="256">

- `G34_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 1015, CLIP encoder, CLIP score 27.3

The woman's green dress is right, but the man wears black, and the red moves to the background. The same attribute-binding problem as G14.

### G35. Role reversal: the usual way round

**Prompt:** *a horse riding an astronaut*

<img src="images/G35_B.jpg" width="256">

- `G35_B.jpg`: DPM-Solver++, 20 steps, guidance 7.5, seed 1017, CLIP encoder, CLIP score 30.3

"A horse riding an astronaut" becomes an astronaut riding a horse. The model follows what it has seen most often, not the word order. The CLIP score is still high (30.3), so CLIP does not notice the mistake either.
