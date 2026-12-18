"""Full-frame reconstruction shared by AEROBLADE and Local Reconstruction Consistency."""
import numpy as np
import torch
from diffusers import AutoencoderKL, VQModel
from huggingface_hub import snapshot_download
from PIL import Image
from torchvision.transforms.v2.functional import to_pil_image

from .benchmark import PROTOCOL


def load_autoencoder(spec):
    variant = spec.get("variant")
    sub = spec.get("subfolder", "vae")
    suffix = f".{variant}" if variant else ""
    root = snapshot_download(spec.get("repository") or spec["model_id"], revision=spec["revision"],
                             allow_patterns=[f"{sub}/config.json",
                                             f"{sub}/diffusion_pytorch_model{suffix}.safetensors"])
    cls = VQModel if spec.get("class") == "VQModel" else AutoencoderKL
    dtype = getattr(torch, spec.get("dtype", "float16"))
    return cls.from_pretrained(root, subfolder=sub, variant=variant, local_files_only=True,
                               use_safetensors=True, torch_dtype=dtype).eval().requires_grad_(False).cuda()


def image_tensor(image):
    array = np.asarray(image).copy()
    return torch.from_numpy(array).permute(2, 0, 1)[None].float().cuda() / 255


@torch.inference_mode()
def reconstruct(model, image, seed, *, local):
    padded = np.pad(np.asarray(image), ((0, -image.height % 8), (0, -image.width % 8), (0, 0)),
                    mode="edge")
    encoded = model.encode(image_tensor(padded).to(model.dtype) * 2 - 1)
    if hasattr(encoded, "latent_dist"):
        latent = encoded.latent_dist.sample(generator=torch.Generator("cpu").manual_seed(seed))
        decoded = model.decode(latent, return_dict=False)[0]
    else:
        decoded = model.decode(encoded.latents, force_not_quantize=True, return_dict=False)[0]
    if not torch.isfinite(decoded).all():
        raise ValueError("Non-finite reconstruction.")
    decoded = decoded[0, :, :image.height, :image.width]
    if not local:
        return to_pil_image((decoded / 2 + 0.5).clamp(0, 1).cpu())
    # Match both reconstruction branches to the same float16-to-uint8 codec.
    arr = decoded.half().cpu().numpy()
    values = np.clip(arr / np.float16(2) + np.float16(0.5), 0, 1)
    return Image.fromarray((values.transpose(1, 2, 0) * np.float16(255)).astype(np.uint8))


class Aeroblade:
    """Ricker et al. image score using the second LPIPS map at its native resolution."""

    def __init__(self):
        import lpips

        cfg = PROTOCOL["AEROBLADE"]
        self.network = lpips.LPIPS(net="vgg", spatial=True).eval().requires_grad_(False).cuda()
        self.autoencoders = [load_autoencoder(spec) for spec in cfg["autoencoders"]]
        self.seed = cfg["reconstruction_seed"]

    def features(self, image):
        import lpips

        x = self.network.scaling_layer(2 * image_tensor(image) - 1)
        return lpips.normalize_tensor(self.network.net(x)[1])

    @torch.inference_mode()
    def __call__(self, image):
        x = self.features(image)
        errors = []
        for model in self.autoencoders:
            y = self.features(reconstruct(model, image, self.seed, local=False))
            layer = self.network.lins[1]((x - y).square())
            errors.append(float(layer.to(device="cpu", dtype=torch.float16).mean()))
        return -min(errors)
