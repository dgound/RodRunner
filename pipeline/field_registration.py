"""Rigid detector XY translation from raw 488 images of one fixed field.

All shifts are displacements from the first acquisition to raw pixels.
Only categorical masks and the segmentation average use rounded shifts.
Raw probe intensities are never resampled. Coordinate correction uses the
original subpixel estimate exactly once.
"""
import numpy as np
from scipy.fft import rfft2, irfft2
from scipy.ndimage import gaussian_filter, distance_transform_edt

MIN_TILES = 5
MIN_CORRELATION = 0.2
MAX_DEVIATION_PX = 1.5


def validate_registration(registration, tp_names):
    """Refuse stale, incomplete or unreliable shifts when reusing masks."""
    if not isinstance(registration, dict) or list(registration) != tp_names:
        raise ValueError("488 registration time points differ from DAPI")
    for name, row in registration.items():
        try:
            valid = (isinstance(row["n_kept"], int) and MIN_TILES <= row["n_kept"] <= 9
                     and MIN_CORRELATION <= row["median_correlation"] <= 1.00001
                     and 0 <= row["mad_y_px"] <= MAX_DEVIATION_PX
                     and 0 <= row["mad_x_px"] <= MAX_DEVIATION_PX
                     and np.isfinite([row["dy_px"], row["dx_px"]]).all()
                     and (name != tp_names[0] or (row["dy_px"] == row["dx_px"] == 0)))
        except (KeyError, TypeError, ValueError):
            valid = False
        if not valid:
            raise ValueError(f"invalid 488 registration at {name}")


def expand_labels_xy(labels, radius):
    """Grow into background by Euclidean distance, independently per plane.

    Equidistant pixels use scipy's spatial tie break, independent of label ID.
    """
    if radius < 0:
        raise ValueError("mask dilation radius must be nonnegative")
    if not radius:
        return labels
    if labels.ndim == 3:
        out = np.empty_like(labels)
        for z, plane in enumerate(labels):
            out[z] = expand_labels_xy(plane, radius)
        return out
    if labels.ndim != 2:
        raise ValueError("expected YX or ZYX labels")
    if not labels.any():
        return labels.copy()
    dist, nearest = distance_transform_edt(labels == 0, return_indices=True)
    return np.where(dist <= radius, labels[tuple(nearest)], 0)


def translate(image, dy, dx):
    """Nearest pixel translation on the last two axes without wraparound."""
    dy, dx = int(round(dy)), int(round(dx))
    if dy == dx == 0:
        return image
    h, w = image.shape[-2:]
    out = np.zeros_like(image)
    if abs(dy) < h and abs(dx) < w:
        y, x = max(0, dy), max(0, dx)
        end_y, end_x = h + min(0, dy), w + min(0, dx)
        out[..., y:end_y, x:end_x] = image[..., y-dy:end_y-dy, x-dx:end_x-dx]
    return out


def raw_labels(labels, registration, tp):
    if registration is None:
        return labels
    row = registration[tp]
    return translate(labels, row["dy_px"], row["dx_px"])


def _tiles(stack):
    if stack.ndim != 3 or min(stack.shape[1:]) < 128:
        raise ValueError("488 registration needs a ZYX stack of at least 128 x 128 pixels")
    image = stack.max(axis=0).astype(np.float32)
    lo, hi = np.percentile(image[::3, ::3], [1, 99.8])
    if not hi > lo:
        raise ValueError("488 projection has insufficient contrast")
    image = image.clip(lo, hi)
    image = gaussian_filter(image, 1.3) - gaussian_filter(image, 8)
    h, w = image.shape
    size = min(512, h // 2, w // 2)
    win = np.hanning(size).astype(np.float32)
    window = win[:, None] * win[None, :]
    for y in np.linspace(0, h-size, 3, dtype=int):
        for x in np.linspace(0, w-size, 3, dtype=int):
            tile = image[y:y+size, x:x+size] * window
            norm = np.linalg.norm(tile)
            yield rfft2(tile / norm) if norm > 0 else None


def _peak(reference, current):
    """Normalized windowed cross-correlation with parabolic peak refinement."""
    n = reference.shape[0]
    corr = irfft2(current * reference.conj(), s=(n, n))
    # Reject large/ambiguous peaks rather than alias a shift outside the tile.
    y, x = np.unravel_index(corr.argmax(), corr.shape)
    y, x = (int((v + n//2) % n - n//2) for v in (y, x))
    v = corr[y, x]
    if max(abs(y), abs(x)) >= n//4 or v < MIN_CORRELATION:
        return None

    def refine(left, right):
        curvature = 2*v - left - right
        return .5 * (right-left) / curvature if curvature > 0 else 0.

    return (y + refine(corr[y-1, x], corr[y+1, x]),
            x + refine(corr[y, x-1], corr[y, x+1]), v)


def estimate(stacks_488):
    """Estimate one translation per TP. Require a majority of nine tiles
    to agree to within 1.5 pixels. Never infer a shift from the genomic probe.
    """
    result = {}
    for tp, stack in stacks_488:
        if tp in result:
            raise ValueError(f"duplicate 488 acquisition {tp}")
        if not result:
            shape = stack.shape
            ref = list(_tiles(stack))
            cur = ref
        else:
            if stack.shape != shape:
                raise ValueError(f"488 shape mismatch at {tp}")
            cur = list(_tiles(stack))
        peaks = [_peak(a, b) for a, b in zip(ref, cur)
                 if a is not None and b is not None]
        good = np.array([p for p in peaks if p is not None], dtype=float)
        if len(good):
            center = np.median(good[:, :2], axis=0)
            good = good[np.linalg.norm(good[:, :2]-center, axis=1) <= MAX_DEVIATION_PX]
        if len(good) < MIN_TILES:
            raise ValueError(f"unreliable 488 registration at {tp}: only {len(good)}/9 tiles agree")
        dy, dx, score = np.median(good, axis=0)
        if not result:
            dy = dx = 0.
        mad_y, mad_x = np.median(np.abs(good[:, :2] - [dy, dx]), axis=0)
        result[tp] = dict(dy_px=float(dy), dx_px=float(dx), n_kept=len(good),
                          median_correlation=float(score), mad_y_px=float(mad_y),
                          mad_x_px=float(mad_x))
    if not result:
        raise ValueError("no 488 acquisitions for registration")
    return result
