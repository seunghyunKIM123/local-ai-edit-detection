"""Fixed COCO assignments, scoring order and experiment metadata."""
import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "benchmark"
PROTOCOL = json.loads((BENCHMARK / "protocol.json").read_text())
GENERATORS = ("sdxl", "flux_fill")
TASKS = ("class_retaining", "class_changing", "color_change", "material_change",
         "pattern_change", "object_removal")
NEGATIVES = ("reference", "blur_s1", "blur_s2", "blur_s4", "noise_s2", "noise_s5",
             "noise_s10", "jpeg_q95", "jpeg_q75", "jpeg_q50", "noise_s50", "noise_s255")
POSITIVES = tuple(f"{g}_{task}" for g in GENERATORS for task in TASKS)
CONDITIONS = POSITIVES + NEGATIVES
AREAS = ("small", "medium", "large")
METHODS = ("AEROBLADE", "RDD", "RIGID", "SDXL VAE", "FLUX VAE", "Both raw", "Both standardized")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_csv(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_record(path, value):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


@dataclass(frozen=True)
class Source:
    image_id: int
    annotation_id: int
    area_bin: str
    fraction: float
    split: str
    seed: int
    prompts: dict[str, str]
    decoded_rgb_sha256: str

    @property
    def name(self):
        return f"coco2017_val_{self.image_id:012d}_ann{self.annotation_id}"


def sources():
    prompts = json.loads((BENCHMARK / "prompts.json").read_text())
    rows = [
        Source(int(r["coco_image_id"]), int(r["annotation_id"]), r["area_bin"],
               float(r["area_fraction"]), r["split"], int(r["seed"]), prompts[r["prompt_set"]],
               r["decoded_rgb_sha256"])
        for r in read_csv(BENCHMARK / "sources.csv")
    ]
    if (len(rows) != 3570 or len({r.image_id for r in rows}) != 3570
            or Counter(r.split for r in rows) != {"development": 60, "initial_evaluation": 240, "new": 3270}
            or Counter(r.area_bin for r in rows) != {"small": 1846, "medium": 1078, "large": 646}
            or any(set(r.prompts) != set(TASKS) for r in rows)):
        raise ValueError("Invalid source manifest or prompt catalog.")
    return sorted(rows, key=lambda r: r.image_id)
