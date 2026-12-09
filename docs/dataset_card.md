# Dataset card: Flickr30k 2,000-pair subset (Group 02)

The data used in every part of Project 2. It is built by `notebooks/01_dataset_preparation.ipynb` (Milestone 1) and described in more detail in `docs/Project2_Dataset_Memo.pdf`.

## Summary

| Item | Value |
|---|---|
| Source | Flickr30k (Young et al., TACL 2014), loaded from Hugging Face [`lmms-lab-encoder/flickr30k`](https://huggingface.co/datasets/lmms-lab-encoder/flickr30k) |
| Size | **2,000** image–caption pairs (from 2,031 photos checked) |
| Split | 1,600 train / 200 validation / 200 test (random, seed 42) |
| Images | center-cropped and resized to 512×512, JPEG quality 95 |
| Captions | one main caption per photo (6–30 words, closest to 15 words), plus the other 4 original captions as `alt_captions` |
| Caption length (main) | 7–23 words, mean 14.0 |
| Check code | `477c680542` (printed by the data cell of notebooks 02–06 when the rebuilt data is identical) |

## Files

| File | What it holds |
|---|---|
| `data/flickr30k_subset/metadata.csv` | `image_id, filename, caption, n_words, alt_captions, orig_width, orig_height, split` |
| `data/flickr30k_subset/dataset_config.json` | every setting and the cleaning counts below |
| `data/flickr30k_subset/sample_pairs.png` | a few example pairs |

The **2,000 photos are not stored in this repository**. Flickr30k photos are for non-commercial research only and stay under their owners' copyright, so the notebooks download and rebuild them exactly from Hugging Face.

## How the subset was made

1. Stream the Flickr30k test split from Hugging Face in a fixed shuffled order (seed 42, buffer 2,000).
2. **Image checks:** drop photos with a short side below 256 pixels or an aspect ratio above 2.0 (30 dropped as too small).
3. **Near-duplicates:** compare perceptual hashes and skip any photo within a Hamming distance of 4 of a photo already kept (and any repeated main caption).
4. **Caption checks** (on all 5 captions of each photo): keep captions of 6–30 words; skip captions with violent or sexual words (a 15-word blocklist, e.g. "gun", "blood", "naked") or with a question mark or too few letters. Of 10,010 captions checked: 9,526 ok, 378 too short, 65 too long, 34 removed by the content filter, 7 other. One photo had no usable caption and was dropped.
5. **Main caption:** the valid caption closest to 15 words.
6. **Crop and resize** to 512×512 (center crop) and split 1,600 / 200 / 200.

## Quality check

CLIP ViT-L/14 matched each caption to the right photo among 500 test pairs with **78.4% top-1** and **95.4% top-5** accuracy (random guess: 0.2%), so the captions describe their photos well (Milestone 1).

## Intended use and limits

- **Intended use:** course research on text-to-image generation: conditioning, evaluation (FID reference set, CLIP score against real photos) and LoRA fine-tuning experiments.
- **Not for:** commercial use, face recognition, or any use that identifies the people in the photos.
- **People and consent:** most photos show everyday scenes with real people who did not agree to be used for image generation. We do not redistribute the photos and keep them out of our results gallery.
- **Bias:** Flickr30k shows everyday scenes photographed by Flickr users (many of them in North America and Europe) and captioned in English by crowd workers, so some places, cultures and groups of people are under-represented. Our results (and any model fine-tuned on this subset) inherit these limits.
- **Small size:** 200 test images make FID noisy (about ±4 by bootstrap); see `docs/Project2_Final_Report.pdf`.
