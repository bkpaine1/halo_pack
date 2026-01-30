"""
HALO Debug Pack: AMD Strix Halo Fixes for ComfyUI
Fixes bf16 precision issues that cause NaN/black images on AMD ROCm

Nodes included:
- HALO VAE Decode/Encode - FP32 VAE to fix numpy bf16 issues
- HALO Model Debug - Check model dtype
- HALO Conditioning Debug - Check text encoder output
- HALO Latent Debug - Check sampler output

By bkpaine1 & Claude - Heroes of the Unified Memory Revolution
GitHub: https://github.com/bkpaine1
"""

import torch
import comfy.model_management as model_management


class HALOVAEDecode:
    """
    HALO VAE Decode - Pure FP32 decode for AMD Strix Halo

    This node bypasses ComfyUI's VAE dtype handling and forces
    everything to FP32 to avoid the bf16->numpy black image bug.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "samples": ("LATENT",),
            "vae": ("VAE",),
        }}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "decode"
    CATEGORY = "HALO"

    def decode(self, vae, samples):
        samples_in = samples["samples"]

        print(f"[HALO-VAE] === DECODE START ===")
        print(f"[HALO-VAE] Latent: dtype={samples_in.dtype}, shape={samples_in.shape}")
        print(f"[HALO-VAE] Latent stats: min={samples_in.min().item():.4f}, max={samples_in.max().item():.4f}")

        # Check for dead latent
        if samples_in.abs().max().item() < 0.001:
            print(f"[HALO-VAE] ⚠️ LATENT IS DEAD (all zeros) - problem is upstream!")

        # Handle video latents
        if vae.latent_dim == 2 and samples_in.ndim == 5:
            samples_in = samples_in[:, :, 0]

        # === THE FIX: Force EVERYTHING to FP32 ===
        device = vae.device

        # Save original state
        original_dtype = vae.vae_dtype
        original_model_dtype = next(vae.first_stage_model.parameters()).dtype

        # FORCE model to fp32
        vae.first_stage_model.to(torch.float32)
        print(f"[HALO-VAE] Forced VAE model to fp32 (was {original_model_dtype})")

        # Load model to GPU
        memory_used = vae.memory_used_decode(samples_in.shape, torch.float32)
        model_management.load_models_gpu([vae.patcher], memory_required=memory_used, force_full_load=vae.disable_offload)

        # Convert latent to fp32
        samples_fp32 = samples_in.to(torch.float32).to(device)
        print(f"[HALO-VAE] Latent converted to fp32 on {device}")

        # DECODE in pure fp32
        try:
            with torch.no_grad():
                decoded = vae.first_stage_model.decode(samples_fp32)

            print(f"[HALO-VAE] RAW decoded: dtype={decoded.dtype}, shape={decoded.shape}")
            print(f"[HALO-VAE] RAW decoded stats: min={decoded.min().item():.4f}, max={decoded.max().item():.4f}, mean={decoded.mean().item():.4f}")

            # Check VAE latent format info
            if hasattr(vae, 'latent_format'):
                lf = vae.latent_format
                print(f"[HALO-VAE] Latent format: {type(lf).__name__}")
                if hasattr(lf, 'scale_factor'):
                    print(f"[HALO-VAE]   scale_factor: {lf.scale_factor}")
                if hasattr(lf, 'shift_factor'):
                    print(f"[HALO-VAE]   shift_factor: {lf.shift_factor}")

            # Process output (handles any VAE-specific output processing)
            pixel_samples = vae.process_output(decoded.float())

            print(f"[HALO-VAE] AFTER process_output: min={pixel_samples.min().item():.4f}, max={pixel_samples.max().item():.4f}")

        finally:
            # Restore original dtype
            vae.first_stage_model.to(original_model_dtype)

        # Move to output format
        pixel_samples = pixel_samples.to(vae.output_device).movedim(1, -1)

        # Ensure fp32 for numpy
        if pixel_samples.dtype != torch.float32:
            pixel_samples = pixel_samples.to(torch.float32)

        print(f"[HALO-VAE] Output: dtype={pixel_samples.dtype}, shape={pixel_samples.shape}")
        print(f"[HALO-VAE] Output stats: min={pixel_samples.min().item():.4f}, max={pixel_samples.max().item():.4f}")

        # Final checks
        has_nan = torch.isnan(pixel_samples).any()
        is_black = pixel_samples.abs().max().item() < 0.001

        if has_nan:
            print(f"[HALO-VAE] ❌ NaN detected in output! Problem is upstream (model or latent).")
        elif is_black:
            print(f"[HALO-VAE] ⚠️ Output is BLACK (all zeros)")
        else:
            print(f"[HALO-VAE] ✓ Output looks valid!")

        print(f"[HALO-VAE] === DECODE COMPLETE ===")

        return (pixel_samples,)


class HALOVAEEncode:
    """
    HALO VAE Encode - Pure FP32 encode for AMD Strix Halo
    """

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "pixels": ("IMAGE",),
            "vae": ("VAE",),
        }}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "encode"
    CATEGORY = "HALO"

    def encode(self, vae, pixels):
        print(f"[HALO-VAE] === ENCODE START ===")

        device = vae.device
        original_model_dtype = next(vae.first_stage_model.parameters()).dtype

        # Force model to fp32
        vae.first_stage_model.to(torch.float32)

        # Load model
        memory_used = vae.memory_used_encode(pixels.shape, torch.float32)
        model_management.load_models_gpu([vae.patcher], memory_required=memory_used, force_full_load=vae.disable_offload)

        # Process and convert to fp32
        pixels_in = vae.process_input(pixels[:,:,:,:3]).to(torch.float32).to(device)

        try:
            with torch.no_grad():
                latent = vae.first_stage_model.encode(pixels_in).to(vae.output_device).float()
        finally:
            vae.first_stage_model.to(original_model_dtype)

        print(f"[HALO-VAE] Encoded: dtype={latent.dtype}, shape={latent.shape}")
        print(f"[HALO-VAE] === ENCODE COMPLETE ===")

        return ({"samples": latent},)


class HALOLatentDebug:
    """
    Debug node - put between sampler and VAE to diagnose black images
    """

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "samples": ("LATENT",),
        }}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "debug"
    CATEGORY = "HALO"

    def debug(self, samples):
        latent = samples["samples"]

        print(f"\n{'='*60}")
        print(f"  HALO LATENT DEBUG")
        print(f"{'='*60}")
        print(f"  dtype:  {latent.dtype}")
        print(f"  shape:  {latent.shape}")
        print(f"  device: {latent.device}")
        print(f"  min:    {latent.min().item():.6f}")
        print(f"  max:    {latent.max().item():.6f}")
        print(f"  mean:   {latent.mean().item():.6f}")
        print(f"  std:    {latent.std().item():.6f}")

        # Problem detection
        has_nan = torch.isnan(latent).any()
        has_inf = torch.isinf(latent).any()
        is_dead = latent.abs().max().item() < 0.001

        if is_dead:
            print(f"\n  ⚠️  LATENT IS DEAD!")
            print(f"      The diffusion model output all zeros.")
            print(f"      This is NOT a VAE problem.")
            print(f"      TRY: --force-fp32 flag or different model")

        if has_nan:
            nan_count = torch.isnan(latent).sum().item()
            print(f"\n  ❌ {nan_count} NaN values!")
            print(f"      Model is producing garbage - precision issue.")

        if has_inf:
            inf_count = torch.isinf(latent).sum().item()
            print(f"\n  ❌ {inf_count} Inf values!")

        if not has_nan and not has_inf and not is_dead:
            print(f"\n  ✓ Latent looks valid!")

        print(f"{'='*60}\n")
        return (samples,)


class HALOConditioningDebug:
    """
    Debug node - check if text encoder conditioning has NaN
    Put after CLIP Text Encode to check conditioning
    """

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "conditioning": ("CONDITIONING",),
        }}

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "debug"
    CATEGORY = "HALO"

    def debug(self, conditioning):
        print(f"\n{'='*60}")
        print(f"  HALO CONDITIONING DEBUG")
        print(f"{'='*60}")

        for i, cond in enumerate(conditioning):
            tensor = cond[0]
            print(f"  Cond[{i}]: dtype={tensor.dtype}, shape={tensor.shape}")
            print(f"    min:  {tensor.min().item():.6f}")
            print(f"    max:  {tensor.max().item():.6f}")
            print(f"    mean: {tensor.mean().item():.6f}")

            if torch.isnan(tensor).any():
                nan_count = torch.isnan(tensor).sum().item()
                print(f"    ❌ {nan_count} NaN values in conditioning!")
                print(f"       TEXT ENCODER is outputting garbage!")
            elif torch.isinf(tensor).any():
                inf_count = torch.isinf(tensor).sum().item()
                print(f"    ❌ {inf_count} Inf values!")
            else:
                print(f"    ✓ Conditioning looks valid")

        print(f"{'='*60}\n")
        return (conditioning,)


class HALOModelDebug:
    """
    Debug node - check model dtype
    Put after model loader
    """

    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "model": ("MODEL",),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "debug"
    CATEGORY = "HALO"

    def debug(self, model):
        print(f"\n{'='*60}")
        print(f"  HALO MODEL DEBUG")
        print(f"{'='*60}")

        # Check model dtype
        try:
            diffusion_model = model.model.diffusion_model
            param = next(diffusion_model.parameters())
            print(f"  Model dtype: {param.dtype}")
            print(f"  Model device: {param.device}")

            if param.dtype == torch.bfloat16:
                print(f"  ⚠️ Model is in bf16 - may cause NaN on ROCm!")
                print(f"     TRY: Load with weight_dtype=fp32 or use --force-fp32")
            elif param.dtype == torch.float32:
                print(f"  ✓ Model is in fp32")
            elif param.dtype == torch.float16:
                print(f"  Model is in fp16")
        except Exception as e:
            print(f"  Could not inspect model: {e}")

        print(f"{'='*60}\n")
        return (model,)


NODE_CLASS_MAPPINGS = {
    "HALOVAEDecode": HALOVAEDecode,
    "HALOVAEEncode": HALOVAEEncode,
    "HALOLatentDebug": HALOLatentDebug,
    "HALOConditioningDebug": HALOConditioningDebug,
    "HALOModelDebug": HALOModelDebug,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "HALOVAEDecode": "HALO VAE Decode (FP32)",
    "HALOVAEEncode": "HALO VAE Encode (FP32)",
    "HALOLatentDebug": "HALO Latent Debug",
    "HALOConditioningDebug": "HALO Conditioning Debug",
    "HALOModelDebug": "HALO Model Debug",
}
