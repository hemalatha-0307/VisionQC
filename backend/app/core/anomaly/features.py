"""ResNet18 patch-feature extraction for PatchCore, CPU-only. Syllabus:
ImageNet-pretrained CNN backbone, intermediate-layer hooks, multi-scale
feature fusion (neighbourhood pooling + upsample + concat).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models import ResNet18_Weights, resnet18

# This machine runs with very little free RAM; unrestricted torch intra-op
# threading has caused intermittent native segfaults under memory pressure
# during long eval/calibration runs. Callers set the thread count for their
# own workload (see config.yaml's torch_threads: eval scripts want 1 for
# maximum reliability, the API server can afford 2 for lower latency).
torch.set_num_threads(1)


def configure_torch_threads(n: int) -> None:
    torch.set_num_threads(max(1, int(n)))

_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


class FeatureExtractor:
    """Wraps a frozen, ImageNet-pretrained resnet18. `extract()` returns the
    fused layer2+layer3 patch-feature grid PatchCore scores against;
    `extract_global()` returns a single pooled embedding used for product
    identification (cosine similarity to each product's mean good image)."""

    def __init__(self, image_size: int = 256, pool_kernel: int = 3) -> None:
        self.image_size = image_size
        self.pool_kernel = pool_kernel
        self.device = torch.device("cpu")

        weights = ResNet18_Weights.IMAGENET1K_V1
        model = resnet18(weights=weights)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.model = model

        self._feats: dict[str, torch.Tensor] = {}
        model.layer2.register_forward_hook(self._make_hook("layer2"))
        model.layer3.register_forward_hook(self._make_hook("layer3"))

        self._mean = torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1)
        self._std = torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1)

    def _make_hook(self, name: str):
        def hook(_module, _inp, out):
            self._feats[name] = out
        return hook

    def preprocess(self, img_bgr: np.ndarray) -> torch.Tensor:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(img_rgb, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(resized).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        t = (t - self._mean) / self._std
        return t.to(self.device)

    @torch.no_grad()
    def extract(self, img_bgr: np.ndarray) -> np.ndarray:
        """Fused patch-feature grid, shape (Hg, Wg, C) — Hg=Wg=image_size/8
        (the layer2 stride), since layer3 is upsampled onto layer2's grid."""
        x = self.preprocess(img_bgr)
        self._feats.clear()
        self.model(x)
        f2, f3 = self._feats["layer2"], self._feats["layer3"]

        k, pad = self.pool_kernel, self.pool_kernel // 2
        f2p = F.avg_pool2d(f2, kernel_size=k, stride=1, padding=pad)
        f3p = F.avg_pool2d(f3, kernel_size=k, stride=1, padding=pad)
        f3u = F.interpolate(f3p, size=f2p.shape[-2:], mode="bilinear", align_corners=False)
        fused = torch.cat([f2p, f3u], dim=1)[0]  # (C, Hg, Wg)
        return fused.permute(1, 2, 0).contiguous().numpy()

    @torch.no_grad()
    def extract_global(self, img_bgr: np.ndarray) -> np.ndarray:
        """Global-average-pooled layer3 feature (C3,) — used only to
        identify which product an image is, not for anomaly scoring."""
        x = self.preprocess(img_bgr)
        self._feats.clear()
        self.model(x)
        f3 = self._feats["layer3"]
        return f3.mean(dim=(2, 3))[0].numpy()


_shared_extractor: FeatureExtractor | None = None


def get_shared_extractor(image_size: int = 256, pool_kernel: int = 3) -> FeatureExtractor:
    """A single resnet18 instance shared across products/requests — the
    backbone itself has no per-product state, only the memory banks differ."""
    global _shared_extractor
    if _shared_extractor is None or _shared_extractor.image_size != image_size or _shared_extractor.pool_kernel != pool_kernel:
        _shared_extractor = FeatureExtractor(image_size=image_size, pool_kernel=pool_kernel)
    return _shared_extractor
