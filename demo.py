"""Self-verification demo for QualiOT (5D blind descriptor + causal spherical BW transport)."""
import io
import numpy as np
from PIL import Image, ImageFilter
from qualiot import (
    QualiOTConfig,
    extract_blind_pixel_descriptors,
    run_causal_transport_stream,
)


def main() -> None:
    rng = np.random.default_rng(42)
    # 1. Verify 5D blind pixel descriptor sensitivity on real JPEG-10 & Blur-2 image
    arr = rng.integers(0, 255, size=(224, 224, 3), dtype=np.uint8)
    clean_img = Image.fromarray(arr, mode="RGB")
    buf = io.BytesIO()
    clean_img.save(buf, format="JPEG", quality=10, subsampling=2)
    buf.seek(0)
    jpeg_img = Image.open(buf).convert("RGB")
    blur_img = clean_img.filter(ImageFilter.GaussianBlur(radius=2.0))

    d_cl = extract_blind_pixel_descriptors(clean_img)
    d_jp = extract_blind_pixel_descriptors(jpeg_img)
    d_bl = extract_blind_pixel_descriptors(blur_img)
    print(f"[Pixel 4D] clean={np.round(d_cl, 3)} | jpeg10={np.round(d_jp, 3)} | blur2={np.round(d_bl, 3)}")
    assert d_jp[0] > d_cl[0], "JPEG-10 should elevate 8x8 seam ratio"
    assert d_bl[1] < d_cl[1], "Blur-2 should lower Laplacian energy"

    # 2. Verify spherical cone re-inflation under simulated ABR burst stream
    n, d = 256, 512
    clean_mean = rng.normal(size=d)
    clean_mean /= np.linalg.norm(clean_mean)
    deg_mean = clean_mean + 0.6 * rng.normal(size=d)
    deg_mean /= np.linalg.norm(deg_mean)

    V = np.zeros((n, d), dtype=np.float32)
    R = np.zeros((n, 5), dtype=np.float32)
    is_burst = np.zeros(n, dtype=bool)
    for t in range(n):
        if 64 <= t < 160:
            is_burst[t] = True
            # Contracted cone + mean shift
            v = deg_mean + 0.18 * rng.normal(size=d)
            R[t] = np.array([0.8, -1.6, -1.5, -1.4, 0.3]) + 0.1 * rng.normal(size=5)
        else:
            v = clean_mean + 0.35 * rng.normal(size=d)
            R[t] = np.array([0.0, 0.0, 0.0, 0.0, 0.0]) + 0.1 * rng.normal(size=5)
        V[t] = (v / np.linalg.norm(v)).astype(np.float32)

    V_hat, rhos = run_causal_transport_stream(V, R, QualiOTConfig())
    var_hi = 1.0 - float(np.sum(V[~is_burst].mean(0) ** 2))
    var_lo = 1.0 - float(np.sum(V[is_burst].mean(0) ** 2))
    var_bw = 1.0 - float(np.sum(V_hat[is_burst].mean(0) ** 2))
    cos_before = float(np.dot(V[is_burst].mean(0), clean_mean))
    cos_after = float(np.dot(V_hat[is_burst].mean(0), clean_mean))

    print(f"[Cone Repair] var_hi={var_hi:.4f} | var_lo={var_lo:.4f} -> var_bw={var_bw:.4f}")
    print(f"[Mean Align ] cos_before={cos_before:.4f} -> cos_after={cos_after:.4f} | burst_rho_mean={rhos[is_burst].mean():.3f}")
    assert var_bw > var_lo and cos_after > cos_before and rhos[is_burst].mean() > 0.8
    print("ALL QUALIOT CAUSAL GEOMETRY CHECKS PASSED.")


if __name__ == "__main__":
    main()
