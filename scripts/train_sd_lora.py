import os
import argparse
import json
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm.auto import tqdm
from transformers import CLIPTokenizer, CLIPTextModel
from diffusers import UNet2DConditionModel, DDPMScheduler, AutoencoderKL
from peft import LoraConfig, get_peft_model

class FlickrSubsetDataset(Dataset):
    def __init__(self, metadata_path, img_dir, tokenizer, size=512):
        self.df = pd.read_csv(metadata_path)
        self.df = self.df[self.df["split"] == "train"].reset_index(drop=True)
        self.img_dir = img_dir
        self.tokenizer = tokenizer
        self.size = size

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row["filename"])
        image = Image.open(img_path).convert("RGB")

        # Prepare pixel values normalized to [-1, 1]
        import numpy as np
        arr = np.asarray(image, dtype=np.float32) / 255.0
        arr = arr * 2.0 - 1.0
        pixel_values = torch.tensor(arr.transpose(2, 0, 1))

        # Tokenize captions
        inputs = self.tokenizer(
            row["caption"],
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt"
        )

        return {
            "pixel_values": pixel_values,
            "input_ids": inputs.input_ids[0]
        }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="runwayml/stable-diffusion-v1-5")
    parser.add_argument("--metadata_path", type=str, default="data/flickr30k_subset/metadata.csv")
    parser.add_argument("--img_dir", type=str, default="data/flickr30k_subset/images")
    parser.add_argument("--output_dir", type=str, default="sd_lora_weights")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=2)
    args = parser.parse_args()

    print("Loading pipeline components...")
    tokenizer = CLIPTokenizer.from_pretrained(args.model_name, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(args.model_name, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(args.model_name, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(args.model_name, subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(args.model_name, subfolder="scheduler")

    # Freeze VAE, text encoder, and base UNet
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)
    unet.requires_grad_(False)

    # Configure LoRA
    lora_config = LoraConfig(
        r=8,
        lora_alpha=8,
        target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        bias="none"
    )
    unet = get_peft_model(unet, lora_config)
    unet.print_trainable_parameters()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae.to(device)
    text_encoder.to(device)
    unet.to(device)

    # Dataset & Loader
    dataset = FlickrSubsetDataset(args.metadata_path, args.img_dir, tokenizer)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(unet.parameters(), lr=args.lr)

    print("Starting training...")
    unet.train()
    for epoch in range(args.epochs):
        progress_bar = tqdm(loader, desc=f"Epoch {epoch}")
        for step, batch in enumerate(progress_bar):
            # Zero out grads
            optimizer.zero_grad()

            # Move inputs to device
            pixel_values = batch["pixel_values"].to(device)
            input_ids = batch["input_ids"].to(device)

            # Project pixels to latents
            latents = vae.encode(pixel_values).latent_dist.sample() * 0.18215

            # Generate noise
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=device).long()
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

            # Text encoding
            encoder_hidden_states = text_encoder(input_ids)[0]

            # Predict noise residual
            noise_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample

            # Loss matching standard MSE
            loss = torch.nn.functional.mse_loss(noise_pred, noise)
            loss.backward()

            optimizer.step()
            progress_bar.set_postfix({"loss": loss.item()})

    # Save LoRA model weights
    os.makedirs(args.output_dir, exist_ok=True)
    unet.save_pretrained(args.output_dir)
    print(f"LoRA weights saved successfully to {args.output_dir}")

if __name__ == "__main__":
    main()
