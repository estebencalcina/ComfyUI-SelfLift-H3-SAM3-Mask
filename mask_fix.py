"""Adapt H3 AV masks for the standard SelfLift sampler."""
import torch
import torch.nn.functional as F


class SelfLiftH3SAM3MaskAdapter:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"latent": ("LATENT",)}}

    RETURN_TYPES = ("LATENT",)
    RETURN_NAMES = ("latent",)
    FUNCTION = "adapt"
    CATEGORY = "MiniMax H3/SAM3"

    def adapt(self, latent):
        result = latent.copy()
        samples = result.get("samples")
        if not getattr(samples, "is_nested", False):
            raise ValueError("Expected H3 nested video+audio samples")
        streams = list(samples.unbind())
        if len(streams) != 2 or streams[0].ndim != 5 or streams[1].ndim != 4:
            raise ValueError("Expected video BCTHW and audio BCST")
        raw = result.get("noise_mask")
        if raw is None:
            raise ValueError("Missing noise_mask")
        if getattr(raw, "is_nested", False):
            masks = list(raw.unbind())
            if len(masks) != 2:
                raise ValueError("Expected exactly two masks")
            m, a = masks
            if not isinstance(a, torch.Tensor) or not torch.isfinite(a).all().item():
                raise ValueError("Invalid audio mask")
        else:
            m = raw
        if not isinstance(m, torch.Tensor) or not torch.isfinite(m).all().item():
            raise ValueError("Invalid video mask")
        b, _, t, h, w = streams[0].shape
        if m.ndim == 4 and b == 1 and m.shape[:2] == (t, 1):
            m = m.permute(1, 0, 2, 3).unsqueeze(0)
        elif m.ndim == 3 and b == 1 and m.shape[0] == t:
            m = m.unsqueeze(0).unsqueeze(0)
        elif m.ndim == 4 and m.shape[0] in (1, b) and m.shape[1] == 1:
            m = m.unsqueeze(2)
        elif m.ndim != 5:
            raise ValueError(f"Unsupported mask shape: {tuple(m.shape)}")
        if m.shape[0] not in (1, b) or m.shape[1] != 1 or m.shape[2] not in (1, t):
            raise ValueError(f"Mask {tuple(m.shape)} incompatible with video {tuple(streams[0].shape)}")
        m = m.float()
        if m.shape[-2:] != (h, w):
            m = F.interpolate(m.reshape(-1, 1, *m.shape[-2:]), size=(h,w), mode="bilinear", align_corners=False).reshape(*m.shape[:-2], h,w)
        result["noise_mask"] = m.clamp(0, 1).contiguous()
        print(f"[SelfLiftH3SAM3MaskAdapter] Video mask {tuple(m.shape)}; audio mask not passed to sampler")
        return (result,)


NODE_CLASS_MAPPINGS = {"SelfLiftH3SAM3MaskAdapter": SelfLiftH3SAM3MaskAdapter}
NODE_DISPLAY_NAME_MAPPINGS = {"SelfLiftH3SAM3MaskAdapter": "SelfLift H3 - SAM3 Mask Adapter"}
