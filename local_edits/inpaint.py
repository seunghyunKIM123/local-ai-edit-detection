"""Run a pinned inpainting checkpoint and retain both raw and composited outputs."""
import numpy as np
from PIL import Image
import torch
from diffusers import FluxFillPipeline, StableDiffusionXLInpaintPipeline
from huggingface_hub import snapshot_download

from .benchmark import PROTOCOL, TASKS
from .images import canvas, composite, read_image, save_png


def pipeline(generator):
    spec = PROTOCOL["generators"][generator]
    sdxl = generator == "sdxl"
    files = ["model_index.json", "scheduler/*", "tokenizer/*", "tokenizer_2/*"]
    if sdxl:
        for component in ("text_encoder", "text_encoder_2", "vae", "unet"):
            files += [component + "/config.json", component + "/*.fp16.safetensors"]
    else:
        files += ["text_encoder/*", "text_encoder_2/*", "transformer/*", "vae/*"]
    path = snapshot_download(spec["model_id"], revision=spec["model_revision"],
                             allow_patterns=files, max_workers=2)
    cls = StableDiffusionXLInpaintPipeline if sdxl else FluxFillPipeline
    opts = {"variant": "fp16", "add_watermarker": False} if sdxl else {}
    model = cls.from_pretrained(path, torch_dtype=getattr(torch, spec["torch_dtype"]),
                                use_safetensors=True, local_files_only=True,
                                low_cpu_mem_usage=True, **opts).to("cuda")
    model.set_progress_bar_config(disable=True)
    return model


@torch.inference_mode()
def generate(model, generator, source, folder):
    spec = PROTOCOL["generators"][generator]
    ref = np.asarray(read_image(folder / "reference.png"))
    with Image.open(folder / "mask.png") as im:
        mask = np.asarray(im) == 255
    image, binary = canvas(ref, mask)
    size = (image.height, image.width)
    extra = {"max_sequence_length": spec.get("max_sequence_length")}
    if generator == "sdxl":
        extra = dict(negative_prompt="", strength=spec["strength"], original_size=size,
                     target_size=size, crops_coords_top_left=(0, 0))
    raw_dir = folder / "raw"
    raw_dir.mkdir(exist_ok=True)
    for task in TASKS:
        key = f"{generator}_{task}.png"
        if (folder / key).exists() and (raw_dir / key).exists():
            continue
        output = model(
            prompt=source.prompts[task], image=image, mask_image=binary,
            height=image.height, width=image.width, output_type="np",
            num_inference_steps=spec["num_inference_steps"], guidance_scale=spec["guidance_scale"],
            generator=torch.Generator("cpu").manual_seed(source.seed), **extra,
        ).images[0]
        if output.shape != (*size, 3) or not np.isfinite(output).all():
            raise ValueError(f"Invalid generator output for {source.name}/{key}.")
        cropped = output[:ref.shape[0], :ref.shape[1]]
        raw = np.rint(np.clip(cropped, 0, 1) * 255).astype(np.uint8)
        save_png(raw_dir / key, raw)
        save_png(folder / key, composite(ref, raw, mask))
