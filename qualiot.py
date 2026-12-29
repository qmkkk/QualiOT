"""
QualiOT: Quality-Kernel Spherical Bures-Wasserstein Optimal Transport for
Adaptive-Bitrate Vision-Language Streams.

Core self-contained NumPy / Pillow / PyTorch implementation of:
  - 5D zero-metadata blind quality descriptor (8x8 seam ratio, Laplacian energy,
    2D-FFT HF/LF ratio, mean gradient, and log CLIP pre-l2 feature norm).
  - Clean-anchored causal exponential quality gate rho_t = 1 - exp(-1.5 * u_t).
  - Quality-kernel conditional moment estimation over a metadata-free unlabeled
    ring buffer (M=256, sigma_r=2.5, kappa_q=8.0).
  - Closed-form O(d) spherical Bures-Wasserstein optimal transport cone
    re-inflation with double-shrunk scale s'_t in [0.85, 1.35] at 1.00x CLIP
    encoder calls.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from PIL import Image


@dataclass
class QualiOTConfig:
    """Single frozen configuration across all datasets, backbones, and codecs."""
    warmup_frames: int = 32
    sigma_r: float = 2.5
    kappa_q: float = 8.0
    bw_scale: bool = True
    use_kernel: bool = True
    s_min: float = 0.85
    s_max: float = 1.35
    max_hist: int = 256
    z_clip: float = 8.0
    var_floor: float = 0.05
    clean_write_thr: float = 0.50
    deg_write_thr: float = 0.15
    exp_slope: float = 1.5


def extract_blind_pixel_descriptors(img: Image.Image) -> np.ndarray:
    """4D no-reference pixel quality descriptor (zero codec metadata):
    [log 8x8 seam ratio, log luminance Laplacian, log 2D-FFT HF/LF ratio, log mean gradient].
    Expects a 224x224 RGB or grayscale PIL image (resizes to 224x224 if needed).
    """
    if img.size != (224, 224):
        img = img.resize((224, 224), Image.Resampling.BILINEAR)
    y = np.asarray(img.convert("L"), dtype=np.float32)
    dx = np.abs(np.diff(y, axis=1))
    dy = np.abs(np.diff(y, axis=0))
    edge = dx[:, 7::8].sum() + dy[7::8].sum()
    b = edge / (2.0 * 224.0 * 27.0)
    interior = (dx.sum() + dy.sum() - edge) / (2.0 * 224.0 * (223.0 - 27.0))
    seam = float(np.log((b + 1e-6) / (interior + 1e-6)))

    lap = y[1:-1, :-2] + y[1:-1, 2:] + y[:-2, 1:-1] + y[2:, 1:-1] - 4.0 * y[1:-1, 1:-1]
    lap_e = float(np.log(np.abs(lap).mean() + 1e-6))

    f = np.abs(np.fft.fftshift(np.fft.fft2(y - y.mean())))
    yy, xx = np.ogrid[:224, :224]
    rr = np.sqrt((yy - 112) ** 2 + (xx - 112) ** 2)
    hf = float(f[(rr >= 40) & (rr <= 112)].mean())
    lf = float(f[(rr >= 4) & (rr < 24)].mean())
    fft_hf = float(np.log((hf + 1e-6) / (lf + 1e-6)))

    grad = float(np.log((dx.mean() + dy.mean()) + 1e-6))
    return np.array([seam, lap_e, fft_hf, grad], dtype=np.float32)


def extract_blind_pixel_descriptors_gpu(
    y_gpu,
    hf_mask=None,
    lf_mask=None,
):
    """Exact PyTorch GPU 4D blind pixel descriptor matching CPU NumPy to <1e-5
    (0.595 ms/img B=1 on RTX 4090). `y_gpu` is a [224, 224] float32 luminance tensor in [0, 255].
    """
    import torch

    if hf_mask is None or lf_mask is None:
        yy, xx = np.ogrid[:224, :224]
        rr = np.sqrt((yy - 112) ** 2 + (xx - 112) ** 2)
        hf_mask = torch.from_numpy((rr >= 40) & (rr <= 112)).to(y_gpu.device)
        lf_mask = torch.from_numpy((rr >= 4) & (rr < 24)).to(y_gpu.device)
    dx = (y_gpu[:, 1:] - y_gpu[:, :-1]).abs()
    dy = (y_gpu[1:, :] - y_gpu[:-1, :]).abs()
    edge = dx[:, 7::8].sum() + dy[7::8, :].sum()
    b = edge / (2.0 * 224.0 * 27.0)
    interior = (dx.sum() + dy.sum() - edge) / (2.0 * 224.0 * (223.0 - 27.0))
    seam = torch.log((b + 1e-6) / (interior + 1e-6))
    lap = y_gpu[1:-1, :-2] + y_gpu[1:-1, 2:] + y_gpu[:-2, 1:-1] + y_gpu[2:, 1:-1] - 4.0 * y_gpu[1:-1, 1:-1]
    lap_e = torch.log(lap.abs().mean() + 1e-6)
    f = torch.fft.fftshift(torch.fft.fft2(y_gpu - y_gpu.mean())).abs()
    fft_hf = torch.log((f[hf_mask].mean() + 1e-6) / (f[lf_mask].mean() + 1e-6))
    grad = torch.log((dx.mean() + dy.mean()) + 1e-6)
    return torch.stack([seam, lap_e, fft_hf, grad])


def make_5d_descriptor(pixel_4d: np.ndarray, pre_l2_feature: np.ndarray) -> np.ndarray:
    """Append 5th descriptor log(||f_t||_2 + 1e-6) from CLIP pre-l2 visual feature."""
    nrm = float(np.linalg.norm(np.asarray(pre_l2_feature, dtype=np.float64)))
    d5 = float(math.log(nrm + 1e-6))
    return np.concatenate([np.asarray(pixel_4d, dtype=np.float32), np.array([d5], dtype=np.float32)])


class QualiOTTransport:
    """Strictly causal O(d) Quality-Kernel Spherical Bures-Wasserstein Transport."""

    def __init__(
        self,
        d: int,
        r_warm: np.ndarray,
        v_warm: np.ndarray,
        cfg: Optional[QualiOTConfig] = None,
    ):
        self.cfg = cfg or QualiOTConfig()
        self.d = int(d)
        self.mu_r = r_warm.mean(axis=0).astype(np.float64)
        self.sd_r = r_warm.std(axis=0).astype(np.float64) + 1e-4

        q_w = [self.q_score(r) for r in r_warm]
        self.q_thr = float(np.quantile(q_w, 0.95) + 0.5)
        self.q_scale = float(np.std(q_w) + 0.5)

        self.sum_hi = v_warm.astype(np.float64).sum(axis=0)
        self.n_hi = float(len(v_warm))

        self.buf_z = np.zeros((self.cfg.max_hist, r_warm.shape[1]), dtype=np.float64)
        self.buf_v = np.zeros((self.cfg.max_hist, self.d), dtype=np.float64)
        self.buf_w = np.zeros(self.cfg.max_hist, dtype=np.float64)
        self.buf_n = 0
        self.buf_ptr = 0

    def _z(self, r: np.ndarray) -> np.ndarray:
        return np.clip((r.astype(np.float64) - self.mu_r) / self.sd_r, -self.cfg.z_clip, self.cfg.z_clip)

    def q_score(self, r: np.ndarray) -> float:
        z = self._z(r)
        return float(
            max(z[0], 0.0)
            + max(-z[1], 0.0)
            + max(-z[2], 0.0)
            + max(-z[3], 0.0)
            + 0.5 * abs(z[4])
        )

    def rho(self, r: np.ndarray) -> float:
        q = self.q_score(r)
        if q <= self.q_thr:
            return 0.0
        u = (q - self.q_thr) / self.q_scale
        return float(1.0 - math.exp(-self.cfg.exp_slope * u))

    def transport(self, r: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, float]:
        """Strictly causal transport of frame embedding v prior to updating state."""
        rh = self.rho(r)
        if rh <= 1e-6 or self.buf_n < 2:
            return v, rh

        m = self.buf_n
        if self.cfg.use_kernel:
            z = self._z(r)
            diff = self.buf_z[:m] - z[None, :]
            dist2 = (diff * diff).sum(axis=1)
            kw = self.buf_w[:m] * np.exp(-0.5 * dist2 / (self.cfg.sigma_r ** 2))
            w_sum = float(kw.sum())
            if w_sum < 1.0:
                kw = self.buf_w[:m]
                w_sum = float(kw.sum())
        else:
            kw = self.buf_w[:m]
            w_sum = float(kw.sum())

        if w_sum < 1.0:
            return v, rh

        mu_lo = (kw @ self.buf_v[:m]) / w_sum
        mu_hi = self.sum_hi / self.n_hi
        ramp = rh * (w_sum / (w_sum + self.cfg.kappa_q))

        if self.cfg.bw_scale:
            var_hi = max(1.0 - float(np.dot(mu_hi, mu_hi)), self.cfg.var_floor)
            var_lo = max(1.0 - float(np.dot(mu_lo, mu_lo)), self.cfg.var_floor)
            ratio = float(np.clip(math.sqrt(var_hi / var_lo), self.cfg.s_min, self.cfg.s_max))
            s_prime = 1.0 + ramp * (ratio - 1.0)
            v_hat = (1.0 - ramp) * v + ramp * (mu_hi + s_prime * (v - mu_lo))
        else:
            v_hat = v + ramp * (mu_hi - mu_lo)

        v_hat = v_hat.astype(np.float32)
        v_hat /= float(np.linalg.norm(v_hat)) + 1e-8
        return v_hat, rh

    def update(self, r: np.ndarray, v: np.ndarray) -> None:
        """Strictly post-prediction causal update of clean anchor and ring buffer."""
        rh = self.rho(r)
        if rh < self.cfg.clean_write_thr:
            w_cl = 1.0 - rh
            self.sum_hi += w_cl * v.astype(np.float64)
            self.n_hi += w_cl
        if rh > self.cfg.deg_write_thr:
            p = self.buf_ptr
            self.buf_z[p] = self._z(r)
            self.buf_v[p] = v.astype(np.float64)
            self.buf_w[p] = rh
            self.buf_ptr = (p + 1) % self.cfg.max_hist
            self.buf_n = min(self.buf_n + 1, self.cfg.max_hist)


def run_causal_transport_stream(
    embeddings: np.ndarray,
    descriptors_5d: np.ndarray,
    cfg: Optional[QualiOTConfig] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run strictly causal single-pass QualiOT transport over a stream of (V, R)."""
    cfg = cfg or QualiOTConfig()
    n, d = embeddings.shape
    w = min(cfg.warmup_frames, n)
    qt = QualiOTTransport(d, descriptors_5d[:w], embeddings[:w], cfg=cfg)
    v_out = np.empty_like(embeddings)
    rhos = np.zeros(n, dtype=np.float32)
    for t in range(n):
        if t < w:
            v_out[t] = embeddings[t]
            rhos[t] = 0.0
        else:
            vh, rh = qt.transport(descriptors_5d[t], embeddings[t])
            v_out[t] = vh
            rhos[t] = rh
            qt.update(descriptors_5d[t], embeddings[t])
    return v_out, rhos
