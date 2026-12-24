import os
from typing import Optional

from huggingface_hub import hf_hub_download
import torch
import torch.nn.functional as F

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


@torch.no_grad()
def _encode_clip_batch(
    clip_model: torch.nn.Module,
    imgs_bchw: torch.Tensor,    # [K, 3, H, W] float32 in [0, 1]
    mean_t: torch.Tensor,       # [1, 3, 1, 1]
    std_t: torch.Tensor,        # [1, 3, 1, 1]
) -> torch.Tensor:
    """Redimensionne en 224x224 bicubique antialiasé, normalise CLIP et retourne `F.normalize(e_I)` `[K, D_clip]`."""
    x = F.interpolate(imgs_bchw.float(), size=(224, 224), mode="bicubic", align_corners=False, antialias=True)
    w_dtype = next(clip_model.parameters()).dtype
    x = ((x.clamp(0.0, 1.0) - mean_t) / std_t).to(dtype=w_dtype)                       # [K, 3, 224, 224]
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(x.is_cuda and w_dtype == torch.bfloat16)):
        feats = clip_model.encode_image(x)                                             # [K, D_clip]
    return F.normalize(feats.float(), dim=-1, eps=1e-6)                                # [K, D_clip]


def load_remoteclip_strict(
    clip_arch: str = "ViT-L-14",
    remoteclip_ckpt: Optional[str] = None,
    device: torch.device = torch.device("cpu"),
):
    """Charge RemoteCLIP (`chendelong/RemoteCLIP`) avec `strict=True` (zéro fallback caché)."""
    import open_clip

    if remoteclip_ckpt is not None and str(remoteclip_ckpt).strip() != "":
        if not os.path.exists(remoteclip_ckpt):
            raise FileNotFoundError(f"[ERREUR FATALE RemoteCLIP] Checkpoint introuvable : '{remoteclip_ckpt}'")
        resolved = remoteclip_ckpt
    else:
        ckpt_filename = f"RemoteCLIP-{clip_arch}.pt"
        print(f"[RemoteCLIP] Téléchargement / cache HuggingFace Hub : chendelong/RemoteCLIP/{ckpt_filename} ...")
        resolved = hf_hub_download(repo_id="chendelong/RemoteCLIP", filename=ckpt_filename)

    model, _, _ = open_clip.create_model_and_transforms(clip_arch)
    ckpt = torch.load(resolved, map_location="cpu")
    state_dict = ckpt["state_dict"] if (isinstance(ckpt, dict) and "state_dict" in ckpt) else ckpt
    model.load_state_dict(state_dict, strict=True)
    for p in model.parameters():
        p.requires_grad_(False)
    clip_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    tokenizer = open_clip.get_tokenizer(clip_arch)
    return model.to(device=device, dtype=clip_dtype).eval(), tokenizer
