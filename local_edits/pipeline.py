"""Resumable runs. Shards partition sources, never versions of a source."""
import gc
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from .benchmark import (BENCHMARK, CONDITIONS, GENERATORS, NEGATIVES, PROTOCOL, ROOT, TASKS,
                        digest, save_record, sources)
from .images import load_annotations, prepare, read_image
from .scoring import combine


def signature():
    files = [*BENCHMARK.glob("*"), ROOT / "requirements-gpu.txt", ROOT / "requirements.txt"]
    files.extend(Path(__file__).with_name(x + ".py") for x in
                 ("benchmark", "images", "inpaint", "autoencoders", "rdd", "dino",
                  "windows", "scoring", "pipeline"))
    return {str(p.relative_to(ROOT)): digest(p) for p in files if p.is_file()}


def initialize(out):
    out.mkdir(exist_ok=True, parents=True)
    manifest = out / "inputs.json"
    current = signature()
    if not manifest.exists():
        tmp = out / f".inputs-{os.getpid()}.json"
        save_record(tmp, current)
        try:
            os.link(tmp, manifest)
        except FileExistsError:
            pass  # A different shard created the common manifest.
        finally:
            tmp.unlink()
    if json.loads(manifest.read_text()) != current:
        raise ValueError("Code or benchmark changed. Use a new output directory.")


def prepare_images(coco, tasks):
    pending = [(s, d) for s, d in tasks if not (d / "prepared.json").exists()]
    if not pending:
        return
    annotations = load_annotations(coco)
    for source, folder in pending:
        folder.mkdir(exist_ok=True, parents=True)
        prepare(coco, annotations, source, folder)
        image = coco / "val2017" / f"{source.image_id:012d}.jpg"
        save_record(folder / "prepared.json", {"source_sha256": digest(image),
                    "mask_sha256": digest(folder / "mask.png"), "conditions": list(NEGATIVES)})
        print("Prepared", source.name, flush=True)


def generate_images(tasks, generator):
    from .inpaint import generate, pipeline

    def complete(folder):
        return all((folder / relative / f"{generator}_{task}.png").is_file()
                   for task in TASKS for relative in (".", "raw"))

    pending = [(s, d) for s, d in tasks if not complete(d)]
    if not pending:
        return
    model = pipeline(generator)
    for source, folder in pending:
        generate(model, generator, source, folder)
        print(generator, source.name, flush=True)


def make_detector(name):
    if name == "aeroblade":
        from .autoencoders import Aeroblade
        return Aeroblade()
    if name == "dino":
        from .dino import DinoDetectors
        return DinoDetectors()
    from .rdd import RDDComponent
    spec = next(m for m in PROTOCOL["RDD"]["models"] if "rdd_" + m["name"] == name)
    return RDDComponent(spec)


def detect(tasks, name):
    pending = [(s, d) for s, d in tasks if not (d / f"{name}.json").exists()]
    if not pending:
        return
    detector = make_detector(name)
    for source, folder in pending:
        values = {}
        for key in CONDITIONS:
            image = read_image(folder / f"{key}.png")
            values[key] = detector(image) if name == "aeroblade" else detector(image, source.name)
        save_record(folder / f"{name}.json", values)
        print(name, source.name, flush=True)


def run(coco, out, limit=None, shard=(0, 1), stage="all"):
    index, count = shard
    if not 0 <= index < count <= 3570 or (limit is not None and not 1 <= limit <= 3570):
        raise ValueError("Invalid source limit or zero-based shard index/count.")
    selected = sources()[:limit][index::count]
    if not selected:
        raise ValueError("Empty shard.")
    initialize(out)
    tasks = [(s, out / "images" / s.name) for s in selected]
    if stage in ("all", "prepare"):
        prepare_images(coco, tasks)
    if stage == "prepare":
        return

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("XFORMERS_DISABLED", "1")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Generation and scoring require a CUDA GPU.")
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if stage in ("all", "generate"):
        for generator in GENERATORS:
            generate_images(tasks, generator)
            gc.collect()
            torch.cuda.empty_cache()
    if stage == "generate":
        return

    names = ["aeroblade", *("rdd_" + m["name"] for m in PROTOCOL["RDD"]["models"]), "dino"]
    for name in names:
        detect(tasks, name)
        gc.collect()
        torch.cuda.empty_cache()
    scores = out / "scores"
    scores.mkdir(exist_ok=True)
    for source, folder in tasks:
        parts = {k: json.loads((folder / f"{k}.json").read_text()) for k in names}
        with Image.open(folder / "mask.png") as image:
            record = combine(parts, np.asarray(image) == 255)
        record.update(source=source.name, area=source.area_bin, split=source.split)
        save_record(scores / f"{source.name}.json", record)
    print(f"Scored {len(tasks)} photographs × {len(CONDITIONS)} conditions in {scores}.")
