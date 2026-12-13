"""DOFA-Large (Dynamic One-For-All) wavelength-conditioned ViT encoder for 0.6 m NAIP.

Pure PyTorch + `timm` implementation compatible with `earthflow/DOFA` (`DOFA_ViT_large_e100.pth`,
MIT code / CC-BY-4.0 weights, ungated) with zero `terratorch` dependency overhead.
Used as a second independent EO foundation model (Arm 7: Clay v1.5 + DOFA-Large) alongside
NVIDIA GeoNeMo Clay v1.5 in the exact same 1 km spatial-block 5-fold CV evaluation.

Apache-2.0 / MIT-compatible — zero proprietary dependencies.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

DOFA_IMG_SIZE = 224
DOFA_PATCH_SIZE = 16
DOFA_EMBED_DIM = 1024
# Official DOFA NAIP wavelengths in micrometers [R, G, B, NIR]
DOFA_NAIP_WAVELENGTHS_UM = (0.665, 0.560, 0.490, 0.842)
# Official DOFA normalization stats for 0-255 uint8 NAIP [R, G, B, NIR]
DOFA_NAIP_MEAN = (110.16, 115.41, 98.15, 139.04)
DOFA_NAIP_STD = (47.23, 39.82, 35.43, 49.86)


@dataclass(frozen=True)
class DofaRuntimeInfo:
    available: bool
    backend: str
    device: str
    checkpoint_name: str | None = None


def _build_dofa_vit_large() -> object:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from timm.models.vision_transformer import Block  # type: ignore[import-not-found]

    def _sincos_1d(embed_dim: int, pos: torch.Tensor) -> torch.Tensor:
        omega = torch.arange(embed_dim // 2, dtype=torch.float32, device=pos.device)
        omega = omega / (embed_dim / 2.0)
        omega = 1.0 / (10000.0**omega)
        out = torch.einsum("m,d->md", pos.reshape(-1), omega)
        return torch.cat([torch.sin(out), torch.cos(out)], dim=1)

    class TransformerWeightGenerator(nn.Module):
        def __init__(
            self, input_dim: int, output_dim: int, embed_dim: int, num_heads: int = 4, num_layers: int = 1
        ) -> None:
            super().__init__()
            layer = nn.TransformerEncoderLayer(
                d_model=input_dim,
                nhead=num_heads,
                activation="gelu",
                norm_first=False,
                batch_first=False,
                dropout=0.0,
            )
            self.transformer_encoder = nn.TransformerEncoder(
                layer, num_layers=num_layers, enable_nested_tensor=False
            )
            self.fc_weight = nn.Linear(input_dim, output_dim)
            self.fc_bias = nn.Linear(input_dim, embed_dim)
            self.wt_num = 128
            self.weight_tokens = nn.Parameter(torch.empty([self.wt_num, input_dim]))
            self.bias_token = nn.Parameter(torch.empty([1, input_dim]))
            nn.init.normal_(self.weight_tokens, std=0.02)
            nn.init.normal_(self.bias_token, std=0.02)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            pos_wave = x
            seq = torch.cat([self.weight_tokens, pos_wave, self.bias_token], dim=0)
            out = self.transformer_encoder(seq)
            weights = self.fc_weight(out[self.wt_num : -1] + pos_wave)
            bias = self.fc_bias(out[-1])
            return weights, bias

    class FCResLayer(nn.Module):
        def __init__(self, linear_size: int = 128) -> None:
            super().__init__()
            self.w1 = nn.Linear(linear_size, linear_size)
            self.w2 = nn.Linear(linear_size, linear_size)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x + F.relu(self.w2(F.relu(self.w1(x))))

    class DynamicMlpOfa(nn.Module):
        def __init__(self, wv_planes: int = 128, kernel_size: int = 16, embed_dim: int = 1024) -> None:
            super().__init__()
            self.wv_planes = wv_planes
            self.kernel_size = kernel_size
            self.embed_dim = embed_dim
            self._num_kernel = kernel_size * kernel_size * embed_dim
            self.weight_generator = TransformerWeightGenerator(wv_planes, self._num_kernel, embed_dim)
            self.scaler = 0.01
            self.fclayer = FCResLayer(wv_planes)

        def forward(self, img_feat: torch.Tensor, wvs: torch.Tensor) -> torch.Tensor:
            inplanes = wvs.size(0)
            waves = self.fclayer(_sincos_1d(self.wv_planes, wvs * 1000.0))
            weight, bias = self.weight_generator(waves)
            dyn_w = (
                weight.view(inplanes, self.kernel_size, self.kernel_size, self.embed_dim)
                .permute(3, 0, 1, 2)
                * self.scaler
            )
            dyn_b = bias.view(self.embed_dim) * self.scaler
            out = F.conv2d(img_feat, dyn_w, bias=dyn_b, stride=self.kernel_size, padding=1)
            return out.flatten(2).transpose(1, 2)

    class DofaViTLarge(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            norm_layer = partial(nn.LayerNorm, eps=1e-6)
            self.patch_embed = DynamicMlpOfa(
                wv_planes=128, kernel_size=DOFA_PATCH_SIZE, embed_dim=DOFA_EMBED_DIM
            )
            self.grid_size = DOFA_IMG_SIZE // DOFA_PATCH_SIZE  # 14
            self.num_patches = self.grid_size**2  # 196
            self.cls_token = nn.Parameter(torch.zeros(1, 1, DOFA_EMBED_DIM))
            self.pos_embed = nn.Parameter(
                torch.zeros(1, self.num_patches + 1, DOFA_EMBED_DIM), requires_grad=False
            )
            self.blocks = nn.ModuleList(
                [
                    Block(DOFA_EMBED_DIM, 16, 4.0, qkv_bias=True, norm_layer=norm_layer)
                    for _ in range(24)
                ]
            )
            self.norm = norm_layer(DOFA_EMBED_DIM)
            self.fc_norm = norm_layer(DOFA_EMBED_DIM)

        def forward_multiring(
            self, x: torch.Tensor, wvs: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Return (global_mean_emb, roof_center_2x2_emb), each [B, 1024]."""
            tokens = self.patch_embed(x, wvs)
            tokens = tokens + self.pos_embed[:, 1:, :]
            cls_tok = (self.cls_token + self.pos_embed[:, :1, :]).expand(tokens.shape[0], -1, -1)
            tokens = torch.cat([cls_tok, tokens], dim=1)
            for blk in self.blocks:
                tokens = blk(tokens)
            spatial = tokens[:, 1:, :]  # [B, 196, 1024]
            global_emb = self.fc_norm(spatial.mean(dim=1))
            g = self.grid_size  # 14 -> center 2x2 tokens = 32x32 px = 19.2m roof core!
            grid = spatial.reshape(x.shape[0], g, g, DOFA_EMBED_DIM)
            roof_emb = self.fc_norm(
                grid[:, g // 2 - 1 : g // 2 + 1, g // 2 - 1 : g // 2 + 1, :].mean(dim=(1, 2))
            )
            return global_emb, roof_emb

    return DofaViTLarge()


class DofaNaipEncoder:
    """Runs `DOFA_ViT_large_e100.pth` on 0.6 m 4-band NAIP [R,G,B,NIR] 224x224 center crops."""

    def __init__(self, weights_path: Path | None = None, *, device: str | None = None) -> None:
        self.weights_path = weights_path
        self._torch = None
        self._model = None
        self._device = None
        self._mean = None
        self._std = None
        self._waves = None
        self.available = False
        self.backend = "unavailable"
        self.device_str = "cpu"

        if weights_path is not None and weights_path.is_file():
            self._init_model(weights_path, device=device)

    def _init_model(self, weights_path: Path, *, device: str | None = None) -> None:
        import torch

        self._torch = torch
        use_cuda = (device is None and torch.cuda.is_available()) or (
            device is not None and device.startswith("cuda") and torch.cuda.is_available()
        )
        dev = torch.device(device or ("cuda:0" if use_cuda else "cpu"))
        self._device = dev
        self.device_str = f"cuda:0 ({torch.cuda.get_device_name(0)})" if use_cuda else "cpu"

        model = _build_dofa_vit_large()
        ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        # Filter to encoder keys present in DofaViTLarge
        model_keys = set(model.state_dict().keys())  # type: ignore[attr-defined]
        filtered = {k: v for k, v in state.items() if k in model_keys}
        missing, _ = model.load_state_dict(filtered, strict=False)  # type: ignore[attr-defined]
        # Allow missing fc_norm/norm depending on checkpoint variant; core blocks & patch_embed must match
        critical_missing = [m for m in missing if m.startswith(("blocks.", "patch_embed."))]
        if critical_missing:
            raise RuntimeError(
                f"DOFA checkpoint {weights_path.name} missing critical keys: {critical_missing[:5]}"
            )
        model.requires_grad_(False).eval().to(dev)  # type: ignore[attr-defined]
        self._model = model
        self._mean = torch.tensor(DOFA_NAIP_MEAN, device=dev, dtype=torch.float32)[
            None, :, None, None
        ]
        self._std = torch.tensor(DOFA_NAIP_STD, device=dev, dtype=torch.float32)[
            None, :, None, None
        ]
        self._waves = torch.tensor(DOFA_NAIP_WAVELENGTHS_UM, device=dev, dtype=torch.float32)
        self.available = True
        self.backend = "dofa-vit-large-cuda" if use_cuda else "dofa-vit-large-cpu"

    def runtime_info(self) -> DofaRuntimeInfo:
        return DofaRuntimeInfo(
            available=self.available,
            backend=self.backend,
            device=self.device_str,
            checkpoint_name=self.weights_path.name if self.weights_path else None,
        )

    def encode_naip_chips(
        self,
        chips_rgbn: np.ndarray,
        *,
        batch_size: int = 32,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Encode (N, 4, 256, 256) [R,G,B,NIR] 0-255 chips (center-cropped to 224x224) -> (global, roof)."""
        if not self.available or self._model is None or self._torch is None:
            raise RuntimeError("DofaNaipEncoder is not initialized with weights.")
        torch = self._torch
        n, _, h, w = chips_rgbn.shape
        r0 = max(0, (h - DOFA_IMG_SIZE) // 2)
        c0 = max(0, (w - DOFA_IMG_SIZE) // 2)
        out_g = np.empty((n, DOFA_EMBED_DIM), dtype=np.float32)
        out_r = np.empty((n, DOFA_EMBED_DIM), dtype=np.float32)

        use_amp = self._device is not None and self._device.type == "cuda"
        amp_dtype = (
            torch.bfloat16
            if (use_amp and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            crop = chips_rgbn[
                start:end, :, r0 : r0 + DOFA_IMG_SIZE, c0 : c0 + DOFA_IMG_SIZE
            ].astype(np.float32)
            x = (torch.from_numpy(crop).to(self._device) - self._mean) / self._std
            with torch.inference_mode():
                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    eg, er = self._model.forward_multiring(x, self._waves)
                out_g[start:end] = eg.float().cpu().numpy()
                out_r[start:end] = er.float().cpu().numpy()
        return out_g, out_r
