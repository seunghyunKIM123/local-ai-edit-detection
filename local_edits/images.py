"""Construct the processed reference, object mask and 11 conventional edits."""
import hashlib
import io
import json

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from .benchmark import NEGATIVES, PROTOCOL, digest


def save_png(path, pixels):
    tmp = path.with_suffix(".tmp.png")
    Image.fromarray(pixels).save(tmp)
    tmp.replace(path)


def read_image(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def load_annotations(coco):
    path = coco / "annotations" / "instances_val2017.json"
    if digest(path) != PROTOCOL["corpus"]["annotations_sha256"]:
        raise ValueError("Expected the original COCO 2017 instance annotation file.")
    return {a["id"]: a for a in json.loads(path.read_bytes())["annotations"]}


def reference_and_mask(coco, source, annotation):
    from pycocotools import mask as mask_api

    if annotation["image_id"] != source.image_id or annotation["iscrowd"]:
        raise ValueError(f"Invalid instance for {source.name}.")
    im = read_image(coco / "val2017" / f"{source.image_id:012d}.jpg")
    w, h = im.size
    polygons = annotation["segmentation"]
    rle = mask_api.merge(mask_api.frPyObjects(polygons, h, w))
    mask = mask_api.decode(rle).astype(np.uint8)
    if abs(float(mask.mean()) - source.fraction) > 1e-12:
        raise ValueError(f"Mask area mismatch for {source.name}.")
    scale = PROTOCOL["preprocessing"]["long_edge"] / max(w, h)
    size = (round(w * scale), round(h * scale))
    ref = im.resize(size, Image.Resampling.LANCZOS)
    mask = Image.fromarray(255 * mask).resize(size, Image.Resampling.NEAREST)
    return np.asarray(ref), np.asarray(mask) == 255


def composite(reference, edited, mask):
    if (reference.shape != edited.shape or mask.shape != reference.shape[:2]
            or mask.dtype != bool or not mask.any() or mask.all()):
        raise ValueError("Expected aligned RGB images and a nonempty partial binary mask.")
    return np.where(mask[..., None], edited, reference)


def controls(reference, mask, sample_id):
    spec = PROTOCOL["conventional_edits"]
    seed = hashlib.sha256(f"{spec['noise_seed']}:{sample_id}".encode()).digest()[:8]
    rng = np.random.default_rng(int.from_bytes(seed, "little"))
    field = rng.standard_normal(reference.shape, dtype=np.float32)
    pixels = reference.astype(np.float32)
    blur = spec["gaussian_blur"]
    for condition in NEGATIVES[1:]:
        family, parameter = condition.split("_")
        value = int(parameter[1:])
        if family == "blur":
            edited = gaussian_filter(pixels, (value, value, 0), mode=blur["boundary_mode"],
                                     truncate=blur["truncate"])
        elif family == "noise":
            edited = pixels + value * field
        else:
            buffer = io.BytesIO()
            Image.fromarray(reference).save(buffer, "JPEG", quality=value,
                                            subsampling=spec["jpeg"]["subsampling"])
            edited = np.asarray(read_image(buffer))
        edited = np.rint(np.clip(edited, 0, 255)).astype(np.uint8)
        yield condition, composite(reference, edited, mask)


def prepare(coco, annotations, source, folder):
    ref, mask = reference_and_mask(coco, source, annotations[source.annotation_id])
    save_png(folder / "reference.png", ref)
    save_png(folder / "mask.png", mask.astype(np.uint8) * 255)
    for condition, pixels in controls(ref, mask, source.name):
        save_png(folder / f"{condition}.png", pixels)


def canvas(reference, mask):
    multiple = PROTOCOL["preprocessing"]["pad_multiple"]
    h, w = mask.shape
    pad = ((0, -h % multiple), (0, -w % multiple))
    image = np.pad(reference, (*pad, (0, 0)), mode="edge")
    binary = np.pad(mask, pad, constant_values=False)
    return Image.fromarray(image), Image.fromarray(binary.astype(np.uint8) * 255)
