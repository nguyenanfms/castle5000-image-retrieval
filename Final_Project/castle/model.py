import threading
import numpy as np


class ClipEncoder:
    def __init__(self, cfg):
        # Lazy import: the UI, doctor and unit tests do not download weights.
        import torch
        import open_clip
        self.torch = torch
        self.lock = threading.RLock()
        if cfg.device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = cfg.device
        if self.device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("Da chon CUDA nhung torch.cuda.is_available() la False. Chay doctor truoc.")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            cfg.model_name, pretrained=cfg.pretrained, device=self.device,
            image_resize_mode=cfg.image_resize_mode,
            cache_dir=str(cfg.cache_dir / "open_clip"))
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(cfg.model_name)

    def _numpy(self, feats):
        feats = feats.float()
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        return feats.cpu().numpy().astype("float32")

    def images(self, images):
        t = self.torch
        with self.lock, t.inference_mode():
            batch = t.stack([self.preprocess(im) for im in images]).to(self.device)
            with t.autocast(device_type="cuda", enabled=self.device.startswith("cuda")):
                features = self.model.encode_image(batch)
            return self._numpy(features)

    def text(self, query):
        t = self.torch
        with self.lock, t.inference_mode():
            # The standard CLIP tokenizer truncates at its context length.
            tokens = self.tokenizer([query]).to(self.device)
            return self._numpy(self.model.encode_text(tokens))[0]

    def clear_oom(self):
        if self.device.startswith("cuda"):
            self.torch.cuda.empty_cache()


class ClipTextEncoder:
    """CPU text tower for the existing ViT-B/32 index in the dual-encoder app."""

    def __init__(self, cfg):
        import open_clip
        import torch
        from huggingface_hub import try_to_load_from_cache
        from open_clip.model import _build_text_tower
        from pathlib import Path

        from .siglip2 import map_cpu_weights

        model_cfg = open_clip.get_model_config(cfg.model_name)
        pretrained = open_clip.get_pretrained_cfg(cfg.model_name, cfg.pretrained)
        repo = pretrained["hf_hub"].rstrip("/")
        checkpoint = try_to_load_from_cache(repo, "open_clip_model.safetensors", cache_dir=cfg.cache_dir / "open_clip")
        if not isinstance(checkpoint, str):
            raise FileNotFoundError("Missing cached CLIP checkpoint. Use SigLIP 2 or prepare the CLIP cache.")
        with torch.device("meta"):
            tower = _build_text_tower(model_cfg["embed_dim"], model_cfg["text_cfg"],
                                      quick_gelu=pretrained.get("quick_gelu", False))
        tower.load_state_dict(map_cpu_weights(Path(checkpoint), torch, {key: key for key in tower.state_dict()}),
                              strict=True, assign=True)
        if tower.attn_mask is not None and tower.attn_mask.is_meta:
            tower.attn_mask = tower.build_causal_mask()
        self.torch = torch
        self.device = "cpu"
        self.tower = tower.eval().requires_grad_(False)
        self.tokenizer = open_clip.get_tokenizer(cfg.model_name)

    def text(self, query):
        with self.torch.inference_mode():
            vector = self.tower(self.tokenizer([query])).float()[0]
            return (vector / vector.norm().clamp_min(1e-8)).numpy()
