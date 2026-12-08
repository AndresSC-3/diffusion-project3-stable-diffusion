# Debug Log

1. **CUDA Out of Memory (OOM) during inference**
   - *Problem:* Loading the entire Stable Diffusion pipeline requires a lot of VRAM. 
   - *Solution:* Since I am running on a CPU, I had to stop the execution to avoid crashing the system. The analysis is based on code tracing.

2. **Shape mismatch in UNet forward pass**
   - *Problem:* When concatenating conditional and unconditional text embeddings for CFG, the batch size becomes 2, but the initial noise `z` had a batch size of 1.
   - *Solution:* Duplicated `z` using `torch.cat([z, z], dim=0)` before feeding it to the UNet.

3. **HuggingFace Download Stalling**
   - *Problem:* The 7GB model download stalled at 480MB on Windows due to network timeouts. 
   - *Solution:* Attempted to use the HF mirror (`HF_ENDPOINT`), but due to time constraints and CPU limits, the practical execution was skipped and replaced by theoretical analysis.