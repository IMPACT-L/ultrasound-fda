"""Fourier Domain Adaptation (FDA) for ultrasound images.

Replaces the magnitude of the low-frequency spectrum of a simulated (source)
image I_s with that of an in vivo (target) image I_t, and keeps the phase of
the source. The output I_{s->t} keeps the structure of the simulated image and
takes on the global appearance (gain, contrast, speckle texture) of the in vivo one.

This is the code for the paper:
    M. Sharifzadeh, A. K. Z. Tehrani, H. Benali, and H. Rivaz, "Ultrasound
    domain adaptation using frequency domain analysis," in 2021 IEEE
    International Ultrasonics Symposium (IUS), pp. 1-4, IEEE, 2021.

Method (Section II-B):

    F_M(I), F_P(I)  magnitude and phase of the 2-D Fourier transform of I  (Eq. 3)
    I = F^-1(F_M(I), F_P(I))                                               (Eq. 4)
    M_a(w, h) = 1  if  -a < 2w/W - 1 < a  and  -a < 2h/H - 1 < a,  else 0  (Eq. 5)
    I_{s->t} = F^-1(M_a * F_M(I_t) + (1 - M_a) * F_M(I_s), F_P(I_s))       (Eq. 6)

with a = alpha in (0, 1), 0.014 by default.

Usage:
    python fda.py  # uses examples/source-simulated.png and examples/target-invivo.png
    python fda.py --source a.png --target b.png --alpha 0.014 --show

By default the result is saved to ``examples/fda-result.png``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

DEFAULT_ALPHA = 0.014


def low_freq_mask(shape: tuple[int, int], alpha: float = DEFAULT_ALPHA) -> np.ndarray:
    """Mask M_alpha of Eq. (5), in the (unshifted) layout returned by ``np.fft.fft2``.

    Eq. (5) is written on the centred spectrum, where 2w/W - 1 is the
    normalized frequency along the width (in [-1, 1), zero at DC) and likewise
    2h/H - 1 along the height. ``2 * np.fft.fftfreq(n)`` gives exactly these
    normalized frequencies for every FFT bin, so no fftshift is needed.

    Args:
        shape: Image size as ``(H, W)`` (rows, columns).
        alpha: Half-width of the window in normalized frequency, ``0 < alpha < 1``.

    Returns:
        Boolean array of shape ``(H, W)``: True inside the low-frequency window.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    h, w = shape
    f_h = 2 * np.fft.fftfreq(h)  # 2h/H - 1 after centring
    f_w = 2 * np.fft.fftfreq(w)  # 2w/W - 1 after centring
    return (np.abs(f_h)[:, None] < alpha) & (np.abs(f_w)[None, :] < alpha)


def fda_source_to_target(src_img: np.ndarray, trg_img: np.ndarray,
                         alpha: float = DEFAULT_ALPHA) -> np.ndarray:
    """Compute I_{s->t} of Eq. (6).

    Args:
        src_img: Simulated (source) image I_s, shape ``(H, W)`` or ``(C, H, W)``.
        trg_img: In vivo (target) image I_t, same shape as ``src_img``.
        alpha: Size of the low-frequency window (see :func:`low_freq_mask`).

    Returns:
        I_{s->t}, same shape as ``src_img`` (not rescaled).
    """
    fft_src = np.fft.fft2(src_img, axes=(-2, -1))   # Eq. (3)
    fft_trg = np.fft.fft2(trg_img, axes=(-2, -1))

    mag_src, pha_src = np.abs(fft_src), np.angle(fft_src)  # F_M(I_s), F_P(I_s)
    mag_trg = np.abs(fft_trg)                              # F_M(I_t)

    mask = low_freq_mask(src_img.shape[-2:], alpha)        # M_alpha, Eq. (5)
    mag_mixed = np.where(mask, mag_trg, mag_src)           # M*F_M(I_t) + (1-M)*F_M(I_s)

    # Eq. (4)/(6): back to the image domain with the source phase. The mask is
    # symmetric about DC, so the result is real up to rounding error.
    return np.real(np.fft.ifft2(mag_mixed * np.exp(1j * pha_src), axes=(-2, -1)))


def fda(src_img: np.ndarray, trg_img: np.ndarray, alpha: float = DEFAULT_ALPHA,
        normalize: bool = False, verbose: bool = False) -> np.ndarray:
    """Adapt a simulated image (source) to the style of an in vivo image (target).

    Images are (H, W) or (H, W, C) arrays in [0, 1], of the same shape. Computes
    I_{s->t} with Eq. (6) and clips it to [0, 1]. The result is not rescaled, so it
    keeps the target's mean intensity (gain). With normalize=True, negative
    values are set to 0 and the result is divided by its maximum instead, so it
    spans [0, 1] but no longer keeps the target's gain. Use fda_source_to_target for the raw output
    of Eq. (6).
    """
    if src_img.shape != trg_img.shape:
        raise ValueError(f"Source and target shapes differ: {src_img.shape} vs {trg_img.shape}")

    if verbose:
        _describe("source", src_img)
        _describe("target", trg_img)

    if src_img.ndim == 3:  # (H, W, C) -> (C, H, W) and back
        result = fda_source_to_target(src_img.transpose(2, 0, 1),
                                      trg_img.transpose(2, 0, 1), alpha).transpose(1, 2, 0)
    else:
        result = fda_source_to_target(src_img, trg_img, alpha)

    if normalize:
        # Set negatives to 0 and scale to a maximum of 1.
        result = np.clip(result, 0, None)
        peak = result.max()
        if peak > 0:
            result /= peak
    else:
        # Eq. (6) can give values outside [0, 1]. Clip rather than rescale:
        # dividing by the maximum would undo the transferred gain.
        result = np.clip(result, 0, 1)

    if verbose:
        _describe("result", result)

    return result


def _describe(name: str, img: np.ndarray) -> None:
    print(f"{name:>7}: shape={img.shape} dtype={img.dtype} "
          f"min={img.min():.4f} max={img.max():.4f}")


def load_grayscale(path: Path) -> np.ndarray:
    """Load an image as a float grayscale array in [0, 1]."""
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.float64) / 255.0


def save_grayscale(path: Path, img: np.ndarray) -> None:
    """Save a [0, 1] float array as an 8-bit grayscale PNG."""
    from PIL import Image

    Image.fromarray(np.round(np.clip(img, 0, 1) * 255).astype(np.uint8), mode="L").save(path)


def show_comparison(src: np.ndarray, trg: np.ndarray, result: np.ndarray) -> None:
    """Display source, target and result side by side."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    titles = ("Source (simulated)", "Target (in vivo)", "FDA result")
    for ax, img, title in zip(axes, (src, trg, result), titles):
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    plt.show()


def main() -> None:
    examples = Path(__file__).resolve().parent / "examples"

    parser = argparse.ArgumentParser(
        description="Fourier Domain Adaptation of a simulated image to an in vivo image's style.")
    parser.add_argument("--source", type=Path, default=examples / "source-simulated.png",
                        help="simulated (source) image")
    parser.add_argument("--target", type=Path, default=examples / "target-invivo.png",
                        help="in vivo (target) image")
    parser.add_argument("--output", type=Path, default=examples / "fda-result.png",
                        help="where to save the result")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA,
                        help="low-frequency window size, Eq. (5) (default: %(default)s)")
    parser.add_argument("--normalize", action="store_true",
                        help="set negative values to 0 and divide the result by its maximum, "
                             "instead of clipping it to [0, 1]")
    parser.add_argument("--show", action="store_true", help="display source, target and result")
    parser.add_argument("--verbose", action="store_true", help="print image statistics")
    args = parser.parse_args()

    src = load_grayscale(args.source)
    trg = load_grayscale(args.target)
    result = fda(src, trg, alpha=args.alpha, normalize=args.normalize, verbose=args.verbose)

    save_grayscale(args.output, result)
    print(f"Saved FDA result to {args.output}")

    if args.show:
        show_comparison(src, trg, result)


if __name__ == "__main__":
    main()
