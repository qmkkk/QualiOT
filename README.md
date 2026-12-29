# QualiOT: Quality-Kernel Spherical Bures–Wasserstein Optimal Transport for Adaptive-Bitrate Vision–Language Streams

Official core implementation of **QualiOT**, a zero-extra-encode ($1.00\times$ CLIP), metadata-free causal optimal-transport front-end for adaptive-bitrate (ABR) vision–language test-time adaptation.

## Key Algorithmic Components

1. **5D Zero-Metadata Blind Quality Descriptor** (`extract_blind_pixel_descriptors`, `make_5d_descriptor`): Extracts four no-reference pixel cues ($8\times 8$ block-seam ratio, luminance Laplacian energy, 2D-FFT HF/LF ratio, mean gradient) plus log CLIP pre-$\ell_2$ feature norm—requiring zero codec headers or bitrate metadata.
2. **Clean-Anchored Causal Exponential Quality Gate** (`QualiOTTransport.rho`): Calibrates $(\boldsymbol{\mu}_r, \boldsymbol{\sigma}_r, q_{\mathrm{thr}}, q_{\mathrm{scale}})$ on the initial 32-frame prefix and maps standardized quality deviations to $\rho_t = 1 - \exp(-1.5\,u_t) \in [0,1)$.
3. **Quality-Kernel Conditional Moment Estimation** (`QualiOTTransport.transport`): Maintains a metadata-free unlabeled ring buffer ($M=256$) and applies Gaussian quality-kernel weights ($\sigma_r=2.5, \kappa_q=8.0$) to automatically separate blocking codecs (JPEG/WebP) from smoothing degradations (downsampling/blur).
4. **Closed-Form $O(d)$ Spherical Bures–Wasserstein Cone Re-Inflation** (`QualiOTTransport.transport`): Reverses codec-induced angular cone contraction on $\mathbb{S}^{d-1}$ via closed-form double-shrunk ambient BW scaling ($s_t' \in [0.85, 1.35]$) and unit-sphere re-projection at strictly $1.00\times$ CLIP encoder calls.

## Quick Start & Self-Verification

```bash
pip install -r requirements.txt
python demo.py
```

`demo.py` verifies real JPEG-10 / Blur-2 pixel-descriptor sensitivity and causal spherical cone re-inflation on CPU.

## Summary of Main Results (13 Datasets × 3 CLIP Backbones × 5 ABR Streams = 195 Suites, 5 Seeds)

| Adapter Family | Native Burst (%) | + QualiOT Burst (%) | Gain ($\Delta$) |
|---|---:|---:|---:|
| Zero-Shot CLIP | 48.83 | **49.68** | **+0.85 pp** ($p_{\mathrm{ds}}=1.22\times 10^{-3}$) |
| TDA | 48.79 | **50.29** | **+1.50 pp** ($p_{\mathrm{ds}}=2.44\times 10^{-4}$, 168/195) |
| PTA | 45.40 | **49.37** | **+3.98 pp** ($p_{\mathrm{ds}}=2.44\times 10^{-4}$, 183/195) |
| BCA | 48.96 | **49.79** | **+0.83 pp** ($p_{\mathrm{ds}}=1.22\times 10^{-3}$, 151/195) |
| SCA | 47.75 | **49.46** | **+1.71 pp** ($p_{\mathrm{ds}}=4.88\times 10^{-4}$, 168/195) |

## Repository Structure

- `qualiot.py`: Core NumPy/Pillow implementation of 5D blind quality descriptors and causal spherical BW optimal transport.
- `demo.py`: Standalone real-codec descriptor and cone re-inflation verification script.
- `requirements.txt`: Minimal runtime dependencies.
- `LICENSE`: MIT license.
