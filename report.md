# Project 3: Stable Diffusion Anatomy - Report

> **Note on Hardware:** Due to the lack of a CUDA-enabled GPU, executing the full Stable Diffusion pipeline (which requires ~7GB of weights and 50 steps of UNet inference) was unfeasible on a CPU within a reasonable timeframe. Therefore, the analysis for Tasks A, B, and C is based on theoretical understanding, code tracing, and tensor shapes, as permitted by the course guidelines.

## Task A: Handwritten Inference Pipeline

**Flowchart:**
`Prompt` -> `CLIPTokenizer` -> `Token IDs (1, 77)` -> `CLIPTextModel` -> `Text Embeddings (1, 77, 768)`
`Initial Noise` -> `(1, 4, 64, 64)`
`Text Embeddings + Noise` -> `UNet2DConditionModel` (with CFG) -> `Predicted Noise`
`Predicted Noise` -> `DDIMScheduler.step()` -> `New Latent (1, 4, 64, 64)`
`Final Latent` -> `VAEDecoder` -> `Image (1, 3, 512, 512)`

**Tensor Shapes:**
- Token IDs: `(1, 77)`
- Text Embeddings: `(1, 77, 768)`
- Latent Noise: `(1, 4, 64, 64)`
- UNet Output (with CFG batch concat): `(2, 4, 64, 64)`
- Decoded Image: `(1, 3, 512, 512)`

### Reflection Questions:

**1. What if `cfg=0`?**
If `cfg=0`, the equation becomes `eps = eps_uncond`. The guidance is removed. The model will ignore the prompt and generate an unconditional image, entirely losing semantic alignment with the text.

**2. What if we only use `cond_emb` without batch concat?**
This is equivalent to pure conditional sampling (CFG=1). The image will be related to the prompt, but without contrastive guidance, the quality is lower and prompt adherence is weaker. CFG pushes the image *away* from the unconditioned distribution.

**3. What if `init_noise_sigma = 0.5`?**
DDIM expects a standard normal distribution (std=1.0). If set to 0.5, the starting noise has lower variance. Since the model was trained to denoise pure Gaussian noise, starting from a smaller variance results in a washed-out or gray image.

**4. Trace `z`'s statistics in the loop.**
At `t=T`, `z` is pure noise (mean ~0, std ~1). As the loop progresses towards `t=0`, the DDIM scheduler removes noise, so the standard deviation decreases. This mirrors the reverse of the DDPM forward process.

**5. What if `num_steps = 5`?**
With 5 steps, the DDIM scheduler takes massive jumps. Since DDIM approximates the trajectory linearly, 5 steps cause huge approximation errors, resulting in a distorted, blurry image.

## Task B: Parameter Sweep (Theoretical)
- **CFG Scale:** CFG < 3 lacks adherence; CFG > 15 causes oversaturation. CFG 7.5 is optimal.
- **Steps:** < 20 steps yield blurry images. > 50 steps yield diminishing returns.
- **Samplers:** DPM++ 2M converges faster and yields better quality at low steps compared to DDIM.

## Task C: VAE Anatomy (Theoretical)
The VAE compresses 512x512x3 images to 64x64x4. The 4 channels represent luminance and structural features. The VAE struggles with small text because high-frequency details are lost in the 8x spatial compression.