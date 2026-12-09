# Project 2 — Text-to-Image Generation Using Transformer and Diffusion Models

IE 7615 Deep Learning for AI · Generative Project · Group 02 (Abdellah Faleh, Jin-Woo Hong, Samuel Tong, Tristan Lyons)

A text-to-image pipeline that turns a caption into a 512×512 image. A Transformer text encoder (CLIP ViT-L/14, or BERT with our trained adapter) produces a 77×768 text embedding, which **our own conditioning code** passes to the U-Net of a latent diffusion model (Stable Diffusion 1.5) as `prompt_embeds`. Built and evaluated on a curated 2,000-pair subset of Flickr30k.

![Pipeline](docs/figures/pipeline.png)

**Headline results** (200 held-out test captions, `m3_evaluation/metrics.csv`): FID 152.3 for our recommended setting against a real-vs-real floor of 145.2; CLIP score 27.6 (real photos: 26.4); caption retrieval R@1 92.0%; **33% faster** than the Milestone 1 baseline (3.24 vs 4.85 s per image on a T4). The model keeps the main subject but often fails on counts, written words, negation and composition: only 7 of 18 new "hard" prompts were fully correct (`m4_demo/`).

## Final deliverables (Milestone 4)

| Deliverable | Where |
|---|---|
| Final report (front page + 7 pages, incl. ethics) | [`docs/Project2_Final_Report.pdf`](docs/Project2_Final_Report.pdf) |
| Generated results gallery (35 examples: prompt, sampler, steps, guidance, seed, caption) | [`docs/Project2_Final_Gallery.pdf`](docs/Project2_Final_Gallery.pdf) and [`gallery/`](gallery/README.md) |
| Presentation slides | [`docs/Project2_Final_Presentation.pdf`](docs/Project2_Final_Presentation.pdf) |
| Demo notebook (live prompt, guidance and speed trade-offs, 18 edge-case prompts) | [`notebooks/07_demo.ipynb`](notebooks/07_demo.ipynb), outputs in [`m4_demo/`](m4_demo/) |
| Command-line inference script | [`scripts/generate.py`](scripts/generate.py) |
| Dataset card (Milestone 1) | [`docs/dataset_card.md`](docs/dataset_card.md), [`docs/Project2_Dataset_Memo.pdf`](docs/Project2_Dataset_Memo.pdf) |
| Integration write-up (Milestone 2) | [`docs/Project2_M2_Integration_Writeup.pdf`](docs/Project2_M2_Integration_Writeup.pdf) |
| Evaluation artifacts (Milestone 3) | [`notebooks/06_evaluation.ipynb`](notebooks/06_evaluation.ipynb), [`m3_evaluation/`](m3_evaluation/) |
| Pinned environment | [`requirements.txt`](requirements.txt), [`environment.yml`](environment.yml) |

## Quick start: run the demo in 3 steps

1. Open [`notebooks/07_demo.ipynb`](notebooks/07_demo.ipynb) in [Google Colab](https://colab.research.google.com) (*File → Upload notebook*, or *File → Open notebook → GitHub* with this repository's URL).
2. *Runtime → Change runtime type → **T4 GPU*** → Save.
3. *Runtime → **Run all*** (about 10 minutes). To try your own caption, change `PROMPT` in section 4 and run that cell again (about 15 s for 4 images).

## Setup

**Option A: Google Colab (recommended, used for all our results).** Every notebook installs what it needs in its first cell. Notebooks 02–07 need a GPU (*T4 GPU*). Nothing else to install.

**Option B: local machine** with an NVIDIA GPU (at least 8 GB of memory):

```bash
git clone https://github.com/abdul6253/IE7615-group-02-project2.git
cd IE7615-group-02-project2

# with venv
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt jupyter

# or with conda
conda env create -f environment.yml && conda activate t2i-group02

jupyter notebook          # run the notebooks from the repository root
```

`requirements.txt` pins every package to the versions used for the final results (Python 3.13.16, PyTorch 2.14.1, Diffusers 0.42.1, Transformers 5.22.1, clean-fid 0.1.35, torchmetrics 1.9.0, Colab T4, CUDA 13.0). On a different CUDA version, install `torch`/`torchvision` from pytorch.org first. The model weights (Stable Diffusion 1.5, CLIP ViT-L/14, BERT base) download automatically from Hugging Face on first use (about 6 GB).

## Data

The 2,000 photos are **not** stored in the repository (Flickr30k is for non-commercial research only). Notebook `01_dataset_preparation` (no GPU, ~10 min) rebuilds them from Hugging Face into `data/flickr30k_subset/` and makes `flickr30k_subset.zip`. Notebooks 02–06 rebuild or unzip the data themselves; their data cell prints a **check code**, and `477c680542` means the data is identical to ours. Captions, splits and settings are in `data/flickr30k_subset/metadata.csv` and `dataset_config.json`; see the [dataset card](docs/dataset_card.md).

## Training

| What | Notebook | GPU / time | Output |
|---|---|---|---|
| BERT → CLIP adapter (17M parameters, 15 epochs, train captions only) | `04_integration_training` | T4, ~11 min | `m2_integration/` (loss logs, checks, encoder comparison) |
| LoRA fine-tuning of the U-Net (rank 8, 800 steps, train photos only) | `04_sd_lora_finetuning` (uses `scripts/train_sd_lora.py`) | T4, varies | `models/sd15-flickr30k-lora/` (ignored by Git) |

The adapter is also retrained inside `06_evaluation` (about 5 minutes) so that the evaluation runs on its own. Notebook `04_sd_lora_finetuning` needs the photos (run notebook 01 first) and `peft`. Training details: `docs/Project2_M2_Training_Logs_Summary.pdf`, `docs/m2_integration_architecture.md`.

## Inference

Notebook [`07_demo.ipynb`](notebooks/07_demo.ipynb), or the script (GPU recommended):

```bash
python scripts/generate.py "a red fox sitting in the snow at sunset"                       # setting B, seed 42
python scripts/generate.py "two cats sleeping on a sofa" --seeds 42 43 44 45 --guidance 5
python scripts/generate.py "a fisherman on a misty lake" --sampler pndm --steps 30 --out outputs/baseline
```

Images are saved as `outputs/seed<seed>.jpg` with a `generation_log.json` (prompt, seed, settings, safety flag). The core of our conditioning path:

```python
def encode(texts):                                                   # caption -> 77 x 768 CLIP text embedding
    ids = pipe.tokenizer(texts, padding="max_length", max_length=77, truncation=True, return_tensors="pt").input_ids
    return pipe.text_encoder(ids.to("cuda"))[0]

image = pipe(prompt_embeds=encode([prompt]), negative_prompt_embeds=encode([""]),   # empty caption for guidance
             num_inference_steps=20, guidance_scale=7.5, generator=torch.Generator("cuda").manual_seed(42)).images[0]
```

## Evaluation: reproduce the headline results

Notebook [`06_evaluation.ipynb`](notebooks/06_evaluation.ipynb) (T4, ~90 min; ~40 min if images are reused):

1. Open it in Colab with a T4 GPU (High-RAM helps). To reuse our images instead of generating them again, zip `m3_evaluation/generated/` and `m3_evaluation/generation_info.json` as `m3_generated.zip` and upload it to the Colab file panel.
2. *Runtime → Run all.* The notebook rebuilds the real photos (for FID), generates any missing images (200 test captions × 6 settings, seed 42 + k), retrains the adapter for setting F, and measures each setting in a **separate process** (a stopped run continues where it stopped when the metrics cell is run again).
3. Results go to `m3_evaluation/` and `m3_evaluation.zip`: `metrics.csv`, `per_image_clip.csv`, alignment tables and all plots.

Expected values (our run): see the table below. Image generation with fp16 on a GPU is not bit-exact across GPUs and library versions, so re-runs can differ slightly; FID moves by about ±4 between resamples, so differences of a few points are noise.

## Results

**Milestone 3 (200 held-out test captions; FID/KID against the 2,000 real photos with clean-fid; ± = bootstrap spread)**

| Set | FID ↓ | KID×1000 ↓ | IS ↑ | CLIP ↑ | R@1 ↑ | s / image |
|---|---|---|---|---|---|---|
| Real test photos (floor) | 145.2 | −0.1 | 11.8 | 26.4 | 83.0% | — |
| A. PNDM 30, guidance 7.5 (M1 baseline) | 150.5 ± 4.0 | 8.4 | 12.3 | 27.7 | 95.5% | 4.85 |
| **B. DPM-Solver++ 20, guidance 7.5 (recommended)** | 152.3 ± 3.9 | 10.0 | 11.3 | 27.6 | 92.0% | 3.24 |
| C. DPM-Solver++ 20, guidance 3 | 147.5 ± 4.2 | 6.0 | 12.1 | 26.5 | 90.5% | 3.24 |
| D. DPM-Solver++ 20, guidance 12 | 155.0 ± 4.0 | 11.5 | 12.2 | 27.8 | 92.0% | 3.24 |
| E. DPM-Solver++ 10, guidance 7.5 | 154.3 ± 3.9 | 10.6 | 12.5 | 27.5 | 92.0% | 1.78 |
| F. BERT + adapter, DPM-Solver++ 20, guidance 7.5 | 150.0 ± 3.5 | 10.4 | 11.5 | 23.3 | 72.5% | 3.24 |

**Milestone 4 (18 new prompts, setting B, seed 1000 + i, `m4_demo/demo_prompts.csv`)**

| Group | Correct by eye | Typical result |
|---|---|---|
| Simple scenes | 3 of 4 | right; a frisbee is missing |
| Counting | 1 of 4 | 2 cats right; 3 apples → 2, 5 children → 4 |
| Written text | 1 of 3 | "23" right; "OPEN" and "HAPPY BIRTHDAY" misspelled |
| Negation | 2 of 3 | "no cars", "no people" work; "without a hat" → a hat |
| Composition | 0 of 4 | objects lost, colours swapped, "a horse riding an astronaut" reversed |

**Earlier milestones:** CLIP caption → photo retrieval 78.4% top-1 among 500 (M1); our denoising loop identical to the official pipeline, and BERT + adapter raises the CLIP score from 9.9 (raw BERT) to 21.4 (M2). Full tables: [`docs/Project2_M1_Report.pdf`](docs/Project2_M1_Report.pdf), [`docs/Project2_M2_Report.pdf`](docs/Project2_M2_Report.pdf).

## Repository structure

```
.
├── notebooks/                              # run in this order (all on Colab; 02–07 need a T4 GPU)
│   ├── 01_dataset_preparation.ipynb        # M1: Flickr30k → 2,000 clean 512×512 pairs
│   ├── 02_clip_embeddings.ipynb            # M1: CLIP tokenization, embeddings, caption → photo retrieval
│   ├── 03_baseline_sd_generation.ipynb     # M1: SD 1.5 baseline, gallery, CLIP scores
│   ├── 04_integration_training.ipynb       # M2: own text → embedding → U-Net → image loop, BERT adapter training
│   ├── 04_sd_lora_finetuning.ipynb         # M2: U-Net LoRA fine-tuning (Jin-Woo)
│   ├── 05_conditional_generation_sweeps.ipynb  # M2: guidance / sampler / noise-schedule sweeps
│   ├── 06_evaluation.ipynb                 # M3: 1,200 held-out images, FID/KID/IS, CLIP alignment, sensitivity
│   └── 07_demo.ipynb                       # M4: live demo, trade-offs, 18 edge-case prompts
├── scripts/
│   ├── generate.py                         # inference from the command line
│   ├── train_sd_lora.py                    # LoRA training loop
│   └── evaluate_sd_conditioning.py         # pretrained vs. LoRA vs. empty-prompt comparison
├── data/flickr30k_subset/                  # metadata.csv, dataset_config.json, sample_pairs.png (no photos)
├── embeddings/                             # M1 CLIP retrieval results
├── baseline_gallery/                       # M1 baseline images, results.csv
├── m2_integration/                         # M2 checks, adapter loss logs, encoder comparison
├── m2_generation/                          # M2 202 images, results.csv (prompt, seed, settings)
├── m3_evaluation/                          # M3 1,200 images (generated/<setting>/), prompts.csv, metrics, plots
├── m4_demo/                                # M4 demo images, demo_prompts.csv (prompt, seed, CLIP score)
├── gallery/                                # M4 curated gallery: images, gallery.csv, README.md
├── docs/                                   # reports, memos, write-up, galleries, dataset card, slides, figures
├── requirements.txt                        # pinned versions
└── environment.yml                         # conda environment (same versions)
```

Two notebooks start with `04`: `04_integration_training` (adapter, Abdellah) and `04_sd_lora_finetuning` (LoRA, Jin-Woo) were written in parallel in Milestone 2 and kept their names so that links in the Milestone 2 documents still work. Generated images in `m2_generation/`, `m3_evaluation/` and `m4_demo/` are JPEG copies (quality 90–92) to keep the repository small.

## Milestone documents

| Milestone | Documents |
|---|---|
| M1: data and baseline | [`Project2_Proposal.pdf`](docs/Project2_Proposal.pdf), [`Project2_M1_Report.pdf`](docs/Project2_M1_Report.pdf), [`Project2_Dataset_Memo.pdf`](docs/Project2_Dataset_Memo.pdf), [`Project2_Baseline_Gallery_Memo.pdf`](docs/Project2_Baseline_Gallery_Memo.pdf), [`m1_baseline_evaluation_review.md`](docs/m1_baseline_evaluation_review.md) |
| M2: integration | [`Project2_M2_Report.pdf`](docs/Project2_M2_Report.pdf), [`Project2_M2_Integration_Writeup.pdf`](docs/Project2_M2_Integration_Writeup.pdf), [`Project2_M2_Samples_Gallery.pdf`](docs/Project2_M2_Samples_Gallery.pdf), [`Project2_M2_Training_Logs_Summary.pdf`](docs/Project2_M2_Training_Logs_Summary.pdf), [`m2_integration_architecture.md`](docs/m2_integration_architecture.md), [`m2_evaluation_review.md`](docs/m2_evaluation_review.md) |
| M3: evaluation | [`Project2_M3_Draft_Report.pdf`](docs/Project2_M3_Draft_Report.pdf), `m3_evaluation/`, `notebooks/06_evaluation.ipynb` |
| M4: final | [`Project2_Final_Report.pdf`](docs/Project2_Final_Report.pdf), [`Project2_Final_Gallery.pdf`](docs/Project2_Final_Gallery.pdf), [`Project2_Final_Presentation.pdf`](docs/Project2_Final_Presentation.pdf), `gallery/`, `m4_demo/`, `notebooks/07_demo.ipynb` |
| Submission checks | [`submission_checklist.md`](docs/submission_checklist.md) |

## Data, models, licences and responsible use

- **Flickr30k:** Young, Lai, Hodosh & Hockenmaier, TACL 2014, via [`lmms-lab-encoder/flickr30k`](https://huggingface.co/datasets/lmms-lab-encoder/flickr30k). Non-commercial research and educational use only; photos stay under their owners' copyright.
- **CLIP ViT-L/14:** [`openai/clip-vit-large-patch14`](https://huggingface.co/openai/clip-vit-large-patch14). **BERT:** [`bert-base-uncased`](https://huggingface.co/bert-base-uncased).
- **Stable Diffusion 1.5:** [`stable-diffusion-v1-5/stable-diffusion-v1-5`](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5), CreativeML OpenRAIL-M licence (its use restrictions apply to how the model and its outputs are used).
- **Apart from a few comparison figures that show real Flickr30k photos next to ours (for example `data/flickr30k_subset/sample_pairs.png` and `m3_evaluation/alignment_*.png`), all images in this repository are AI-generated.** The safety checker was on for every run. Our generated images carry no invisible watermark; please do not present them as real photos. See section 7 of the final report for consent, deepfakes, copyright, bias and environmental cost.

## Team (Group 02)

| Member | Role | Contribution and responsibility |
|---|---|---|
| Abdellah Faleh | Technical lead | Built and ran the data, CLIP and baseline notebooks (01–03), the integration, adapter and sweep notebooks (04–05), the evaluation notebook (06) and the demo notebook (07); wrote the proposal, memos, milestone reports, final report, galleries and documentation |
| Jin-Woo Hong | Experiments | Reran the notebooks to check the baseline and added the recommendation to the evaluation review; built and ran the LoRA fine-tuning of the U-Net (notebook 04_sd_lora_finetuning, training and evaluation scripts) and updated notebook 03 to pass explicit CLIP embeddings |
| Samuel Tong | Evaluation | Reran notebooks 02 and 03 to check they reproduce; wrote the Milestone 1 evaluation review and the Milestone 2 review of guidance, sampler and text-encoder results, which proposed the Milestone 3 evaluation plan (FID, Inception Score, CLIP score) |
| Tristan Lyons | Documentation | Keeps the repository organized and submits on Canvas; wrote the submission checklists and checked the repository and reports against every requirement; main contact with the teaching staff |
