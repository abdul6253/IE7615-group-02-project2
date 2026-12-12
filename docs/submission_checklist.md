# Milestone 1 — Canvas Submission Checklist

- [x] Select image-caption dataset. (`Flickr30k`)
- [x] Curate a working subset of 1-5k image-caption pairs applying consistent rezizing, normalization, and caption-cleaning pipeline. (`notebooks/01_dataset_preparation.ipynb`)
- [x] Setup and configure enviornment.
- [x] Build a notebook that loads CLIP, tokenizes captions, computes image and text embeddings for a sample of pairs, and verifies the pipeline runs end-to-end. (`notebooks/02_clip_embeddings.ipynb`)
- [x] Generate images for 10-20 representative prompts drawn from curated dataset using stable diffusion. (`notebooks/03_baseline_sd_generation.ipynb`)
- [x] Write intial project proposal. (`docs/Project2_Proposal.pdf`)
- [x] Initialize and setup GitHub repository for project 2 including all files described above and a README documenting how to setup/reproduce the enviornment and rerun the baseline. (`README.md`)
- [x] Repo set to public per direct confirmation from Priyanka/TA
- [X] All team members have an individual commit in `main`
- [X] Final commit hash recorded for submission
- [X] Submitted via Canvas: repo link + commit hash

---

# Milestone 2 — Canvas Submission Checklist

- [x] Integrate CLIP text embeddings into a diffusion pipeline as the conditioning signal. Document the architecture and text → embedding → conditioning → image workflow.
- [x] Build or configure a text-conditional diffusion model (unconditional DDPM extended with text conditioning or a pretrained pipeline such as Stable Diffusion). Document any modifications to the conditioning pathway.
- [x] Generate baseline conditional images for a fixed set of representative prompts from the curated dataset. Save generated images, prompts, and random seeds.
- [x] Implement a classifier-free guidance scale experiment using at least three different guidance settings on the same baseline prompts. Compare output quality, prompt alignment, and diversity.
- [x] Save representative outputs from the guidance-scale experiment for the final gallery.
- [x] Implement a noise schedule or sampling experiment by varying at least one of the following: linear vs. cosine noise schedule, number of sampling steps, or DDPM vs. DDIM sampler.
- [x] Compare image quality and computational trade-offs across noise schedule/sampling configurations. Save representative outputs and parameter settings.
- [x] Capture training or inference diagnostics, including loss curves (or sampler diagnostics for pretrained inference-only pipelines), training/inference time, GPU memory usage, and any instability encountered.
- [x] Create an integration write-up (PDF, 1–2 pages) containing an architecture diagram, explanation of how text embeddings flow into the diffusion model, and any modifications made to a pretrained pipeline. (`docs/Project2_M2_Integration_Writeup.pdf`)
- [x] Create a generated samples gallery (PDF or notebook export) containing baseline conditional outputs, guidance-scale comparisons, and noise-schedule/sampling comparisons, with prompts and parameter settings labeled. (`docs/Project2_M2_Samples_Gallery.pdf`)
- [x] Create a training logs and summary document (PDF or Markdown, 1–2 pages) containing loss curves, runtime metrics, parameter-tuning observations, and lessons learned. (`docs/Project2_M2_Training_Logs_Summary.pdf`)
- [x] Create an integration/training notebook documenting the model setup, text-conditioning integration, and training or configuration process. (`notebooks/04_integration_training.ipynb`)
- [x] Create a conditional-generation notebook implementing baseline generation and guidance-scale/noise-schedule parameter sweeps. (`notebooks/05_conditional_generation_sweeps.ipynb`)
- [x] Update the GitHub README with environment setup instructions, notebook descriptions, model architecture, and steps to reproduce the experiments. (`README.md`)
- [x] Ensure all generated samples, prompts, random seeds, experiment configurations, and relevant logs are saved in the repository.
- [x] Verify that all notebooks run successfully and that the experiments can be reproduced using the documented instructions.
- [x] Push all final notebooks, documentation, generated samples, and supporting artifacts to the team's GitHub repository.
- [x] Record the final Git commit hash or release tag for submission.
- [x] Submit via Canvas: updated GitHub repository link + commit hash/release tag, integration write-up, generated samples gallery, training logs and summary, and notebook artifacts.

---

# Milestone 3 — Canvas Submission Checklist

- [x] Compute FID and IS on held-out set of generated images using clean-fid and torchmetrics. (`notebooks/06_evaluation.ipynb`)
- [x] Record FID/IS numerical results, held-out sample sizes, and reference distribution used for evaluation. (`notebooks/06_evaluation.ipynb`/`docs/Project2_M3_Draft_Report.pdf`)
- [x] Analyze what the FID/IS results mean for our pipeline, including what the metrics capture and what they miss as well as what higher/lower scores represent. (`docs/Project2_M3_Draft_Report.pdf`)
- [x] Curate representative set of prompts covering successful and unsuccessful generation cases for qualitative prompt-to-image alignment analysis. (`notebooks/06_evaluation.ipynb`)
- [x] Evaluate prompt-to-image alignment using CLIP-based alignment scoring. (`notebooks/06_evaluation.ipynb`)
- [x] Document which prompt categories perform well, poorly, and common patterns observed in generation failure.
- [x] Conduct parameter-sensitivity study varying a minimum of three dimensions from: guidance scale, noise schedule, number of sampling steps, sampler choice, and embedding choice. (`notebooks/06_evaluation.ipynb`)
- [x] Generate plots/tables visualiziung parameter-sensitivity tradeoffs  (quality vs compute, alignment vs diversity).
- [x] Compare at least two model variants or conditioning configurations using the same prompts and evaluation metrics. (`notebooks/06_evaluation.ipynb`)
- [x] Document comparitive evaluation results.
- [x] Build evaluation notebook with reproducible FID/IS computation, prompt-alignment scoring, and parameter-sensitivity experiments. (`notebooks/06_evaluation.ipynb`)
- [x] Organize all held-out generated images, evaluation prompts, and random seeds in the repository so results can be independently verified. (`m3_evaluation/*`)
- [x] Save evaluation results, including FID/IS values, alignment scores, parameter-sensitivity visualizations, and comparative evaluation results. (`m3_evaluation/*`/`notebooks/06_evaluation.ipynb`/`docs/Project2_M3_Draft_Report.pdf`)
- [x] Draft final project report (4-6 page target for the draft). (`docs/Project2_M3_Draft_Report.pdf`)
- [x] README updated with evaluation instructions, metric definitions, experiment configs, and steps to reproduce results. (`README.md`)
- [x] Verify the evaluation notebook runs successfully start to finish and all results are reproduced.
- [x] Commit all evaluation artifacts, generated samples, prompts, seeds, and documentation to the project repo.
- [x] Record final commit hash for submission.
- [x] Submit to Canvas.

---

# Milestone 4 — Canvas Submission Checklist

- [x] Write final 6-8 page report covering introduction/motivation, background/related work, methodology/model architecture, experimental setup and results, analysis/discussion, and conclusion. (`docs/Project2_Final_Report.pdf`)
- [x] Incorporate evaluation from M3 (FID/IS metrics, prompt-alignment analysis, parameter sensitivity experiments, and visualizations) in final report.
- [x] Write dedicated ethical considerations and conclusion section covering consent in training data, deepfakes, copyright, environmental cost, and representation and bias. Include mitigation strategies with analysis.
- [x] Write final conclusion summarizing key findings, limitations, learnings, and future improvement potential.
- [x] Curate minimum 20 prompt->image examples demonstrating range of the pipeline's behavior, including strong successes, partial successes, characteristic failures, and edge cases. (`docs/Project2_Final_Gallery.pdf`)
- [x] Label each generated example with its original prompt, key parameter settings, and a short caption explaining what the example illustrates.
- [x] Finalize GitHub repo with pinned dependencies and reproducible enviornment specification. (`requirements.txt`/`environment.yml`)
- [x] Update README with clear instructions for environment setup, model training, image inference, evaluation, and reproducing headline results. (`readme.md`)
- [x] Organize and clean up project notebooks as necessary so reviewer can easily navigate the dataset preparate, embedding, integration, training, generation, and evaluation workflows. (`notebooks/*`)
- [x] Include dataset card from M1 in final repo. (`docs/dataset_card.md`)
- [x] Include integration writeup from M2 in the final repo. (`docs/Project2_M2_Integration_Writeup.pdf`)
- [x] Include all evaluation artifacts from M3 in final repo. (`m3_evaluation/*`)
- [x] Prepare presentation slide deck for 15-20 min demo. (`docs/Project2_Final_Presentation.pdf`)
- [x] Create demo notebook in preparation for live demo during presentation. (`notebooks/07_demo.ipynb`)
- [x] Perform repo hygeine pass.
- [x] Commit final changes to the repo.
- [x] Record final commit hash for submission.
- [x] Submit to Canvas.