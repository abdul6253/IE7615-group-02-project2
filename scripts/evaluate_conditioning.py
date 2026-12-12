import os
import json
import pandas as pd
import torch
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from diffusers import StableDiffusionPipeline
from safetensors.torch import load_file

def main():
    # Setup directories
    os.makedirs("evaluation", exist_ok=True)

    # Load 6 fixed captions from the validation split
    metadata = pd.read_csv("data/flickr30k_subset/metadata.csv")
    val_df = metadata[metadata["split"] == "val"].reset_index(drop=True)
    eval_captions = val_df["caption"].head(6).tolist()
    print(f"Selected {len(eval_captions)} validation captions for systematic evaluation:")
    for idx, cap in enumerate(eval_captions):
        print(f"  {idx+1}: {cap}")

    # Load evaluation metric model
    clip_model_id = "openai/clip-vit-base-patch32"
    clip_model = CLIPModel.from_pretrained(clip_model_id).to("cuda")
    clip_processor = CLIPProcessor.from_pretrained(clip_model_id)

    base_model_id = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    torch_dtype = torch.float16

    # Helper to calculate CLIP Similarity Scores
    def get_clip_similarities(images, texts):
        inputs = clip_processor(text=texts, images=images, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            outputs = clip_model(**inputs)
        # Normal cosine similarity from CLIP features
        image_embeds = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
        text_embeds = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
        similarity_matrix = torch.matmul(image_embeds, text_embeds.t())
        return similarity_matrix.cpu().numpy()

    # Dictionary to hold the generated images
    results = {"pretrained_correct": [], "lora_correct": [], "lora_empty": []}

    # Condition 1: Pretrained model + Correct Caption
    print("\nGenerating using Pretrained Model + Correct Caption...")
    pipeline = StableDiffusionPipeline.from_pretrained(base_model_id, torch_dtype=torch_dtype).to("cuda")
    pipeline.set_progress_bar_config(disable=True)
    for i, caption in enumerate(eval_captions):
        generator = torch.Generator(device="cuda").manual_seed(42)
        img = pipeline(caption, num_inference_steps=30, guidance_scale=7.5, generator=generator).images[0]
        results["pretrained_correct"].append(img)

    # Condition 2 & 3: LoRA Model
    print("Loading and activating LoRA weights...")
    # Fix: Clean and load keys to align with standard diffusers UNet
    raw_state_dict = load_file("sd_lora_weights/adapter_model.safetensors")
    cleaned_state_dict = {}
    for k, v in raw_state_dict.items():
        # Strip PEFT wrappers to match direct diffusers U-Net attention layers
        new_key = k
        if new_key.startswith("base_model.model."):
            new_key = new_key.replace("base_model.model.", "")
        # Prepend 'unet.' prefix so diffusers load_lora_weights correctly routes it to the unet
        cleaned_state_dict[f"unet.{new_key}"] = v

    # Load weights explicitly utilizing correct target prefix
    pipeline.load_lora_weights(cleaned_state_dict)
    pipeline.fuse_lora(lora_scale=1.0)

    print("Generating using LoRA Model + Correct Caption...")
    for i, caption in enumerate(eval_captions):
        generator = torch.Generator(device="cuda").manual_seed(42)
        img = pipeline(caption, num_inference_steps=30, guidance_scale=7.5, generator=generator).images[0]
        results["lora_correct"].append(img)

    print("Generating using LoRA Model + Empty Prompt...")
    for i, _ in enumerate(eval_captions):
        generator = torch.Generator(device="cuda").manual_seed(42)
        img = pipeline("", num_inference_steps=30, guidance_scale=7.5, generator=generator).images[0]
        results["lora_empty"].append(img)

    # Calculate Metrics for each setup
    metrics = {}
    for condition_name, images in results.items():
        # Compute the full similarity matrix between images and evaluation captions
        sim_matrix = get_clip_similarities(images, eval_captions)

        # Diagonal values are correct pairs
        correct_scores = np.diag(sim_matrix)

        # Off-diagonal values are mismatched pairs
        mask = ~np.eye(sim_matrix.shape[0], dtype=bool)
        mismatched_scores = sim_matrix[mask]

        # Retrieve top-1 accuracy (is the matching caption the highest similarity for the image?)
        top1_predictions = np.argmax(sim_matrix, axis=1)
        top1_accuracy = np.mean(top1_predictions == np.arange(len(eval_captions)))

        metrics[condition_name] = {
            "average_correct_similarity": float(np.mean(correct_scores)),
            "average_mismatched_similarity": float(np.mean(mismatched_scores)),
            "top_1_retrieval_accuracy": float(top1_accuracy)
        }

    # Save metrics JSON
    with open("evaluation/prompt_conditioning_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== PROMPT CONDITIONING METRICS ===")
    print(json.dumps(metrics, indent=2))

    # Save Grid for visual comparison (6 rows x 3 columns)
    grid_w, grid_h = 512 * 3, 512 * 6
    grid_img = Image.new("RGB", (grid_w, grid_h))
    for idx in range(6):
        grid_img.paste(results["pretrained_correct"][idx], (0, idx * 512))
        grid_img.paste(results["lora_correct"][idx], (512, idx * 512))
        grid_img.paste(results["lora_empty"][idx], (512 * 2, idx * 512))
    grid_img.save("evaluation/conditioning_grid.png")
    print("\nGrid visualization saved successfully to evaluation/conditioning_grid.png")

if __name__ == "__main__":
    main()
