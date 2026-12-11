# ComfyUI SelfLift H3 SAM3 Mask Adapter

Experimental standalone node for standard `SelfLiftH3Sampler` (not Avatar). Resolves the initial `torch.isfinite(): ... must be Tensor, not NestedTensor` validation failure by extracting the video mask from the H3 AV mask container and normalizing it to BCTHW. Preserves the nested video/audio **samples**, but intentionally does not pass the separate audio mask. Original audio preservation is not guaranteed; use original source audio at final mux if required. Further sampler compatibility is not verified.

## Installation
Clone this repository into `ComfyUI/custom_nodes/` or use Manager > Install via Git URL after publishing it. Restart ComfyUI. No extra pip dependencies beyond ComfyUI/PyTorch.

## Usage
Replace `Avatar H3 · Fix SAM3 Mask BCTHW` immediately before the standard SelfLift sampler with `SelfLift H3 - SAM3 Mask Adapter`. Connect the same LATENT input and output. Keep the original Avatar node installed for Avatar workflows. No global monkey patches.

## Validation
CPU shape tests and Python syntax checks only; no GPU or full ComfyUI execution test. If a subsequent error occurs, provide the full traceback.
