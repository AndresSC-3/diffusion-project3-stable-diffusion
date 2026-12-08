# Reading Note: LDM (Rombach et al., 2022)

## Core Idea
The paper shifts the diffusion process from pixel space to a **latent space**. A pre-trained VAE compresses images into a smaller latent representation. The diffusion model learns to denoise this compact latent.

## Architecture
- **VAE:** Compresses 512x512x3 to 64x64x4 (compression factor of 8).
- **UNet:** The core denoising model, modified to accept text conditioning via cross-attention.
- **CLIP:** Encodes text prompts into embeddings, injected into the UNet.

## Why Latent Space?
- **Efficiency:** Denoising a 64x64 latent requires far less compute than a 512x512 image.
- **Focus:** The VAE removes imperceptible high-frequency details, letting the UNet focus on semantics.

## Limitations
- **Text Generation:** VAEs struggle to perfectly reconstruct small, high-frequency details like text.
- **Resolution:** SD 1.5 is trained at 512x512. Higher resolutions cause object duplication.