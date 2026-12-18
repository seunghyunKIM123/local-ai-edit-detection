"""Combine detector components, with masks available only for post hoc analysis."""
import numpy as np

from .benchmark import CONDITIONS, METHODS, PROTOCOL
from .windows import coverage


def aggregate_rdd(parts):
    """Average the three models before squaring and then average the seeds."""
    image = np.array([p["image"] for p in parts])
    latent = np.array([p["latent"] for p in parts])
    if latent.shape != (len(PROTOCOL["RDD"]["models"]), len(PROTOCOL["RDD"]["latent_branch"]["seeds"])):
        raise ValueError("Missing RDD model or seed.")
    return float((-image.mean() * latent.mean(axis=0)**2).mean())


def combine(components, mask):
    overlap = coverage(mask)
    records = {}
    for key in CONDITIONS:
        features = components["dino"][key]
        parts = [components["rdd_" + spec["name"]][key] for spec in PROTOCOL["RDD"]["models"]]
        scores = {"AEROBLADE": components["aeroblade"][key], "RDD": aggregate_rdd(parts),
                  **{m: features[m] for m in METHODS[2:]}}
        if not np.isfinite(list(scores.values())).all():
            raise ValueError("Non-finite image score.")
        records[key] = {"scores": scores, "mean": features["mean"],
                        "coverage": float(overlap[features["winner"]])}
    return {"images": records, "mean_overlap": float(overlap.mean()), "max_overlap": float(overlap.max())}
