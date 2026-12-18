"""Mask-free window scoring and a separate post hoc coverage measurement."""
import numpy as np

from .benchmark import PROTOCOL


def boxes(width, height):
    cfg = PROTOCOL["local_consistency"]["geometry"]
    size, stride = cfg["native_crop_size"], cfg["native_crop_stride"]

    def starts(n):
        last = max(n - size, 0)
        values = list(range(0, last + 1, stride))
        if values[-1] != last:
            values.append(last)
        return values

    return [(x, y, x + size, y + size) for y in starts(height) for x in starts(width)]


def local_scores(distances):
    """Rows are SDXL and FLUX VAE cosine distances on a common window grid."""
    values = np.asarray(distances, dtype=np.float64)
    if (values.ndim != 2 or values.shape[0] != 2 or values.shape[1] == 0
            or not np.isfinite(values).all()):
        raise ValueError("Expected finite distances on a nonempty grid for both VAEs.")
    moments = PROTOCOL["local_consistency"]["moments"]
    raw = -values.min(axis=1)
    z = (raw - moments["clean_reference_mean"]) / moments["clean_reference_population_std"]
    winner = int(np.argmin(values[np.argmax(z)]))
    return {"SDXL VAE": float(raw[0]), "FLUX VAE": float(raw[1]), "Both raw": float(raw.max()),
            "Both standardized": float(z.max()), "mean": (-values.mean(axis=1)).tolist(),
            "winner": winner}


def coverage(mask):
    """Use the mask only after the winning window and scores have been fixed."""
    h, w = mask.shape
    side = PROTOCOL["local_consistency"]["geometry"]["native_crop_size"]
    padded = np.pad(mask, ((0, max(0, side - h)), (0, max(0, side - w))), mode="edge")
    return np.array([padded[t:b, l:r].mean() for l, t, r, b in boxes(w, h)])
