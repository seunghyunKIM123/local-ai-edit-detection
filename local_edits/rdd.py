"""RDD, implemented from Choi et al. with the choices in benchmark/protocol.json."""
import hashlib
from pathlib import Path

from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from huggingface_hub import snapshot_download
import lpips
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from transformers import CLIPTextModel, CLIPTokenizer

from .autoencoders import image_tensor
from .benchmark import PROTOCOL


def pad_eight(x):
    h, w = x.shape[-2:]
    return F.pad(x, (0, -w % 8, 0, -h % 8), mode="replicate")


def download(spec):
    suffix = ".fp16.safetensors" if spec["variant"] else ".bin"
    text = "model.fp16.safetensors" if spec["variant"] else "pytorch_model.bin"
    files = ["model_index.json", "tokenizer/*", "scheduler/scheduler_config.json",
             "text_encoder/config.json", "text_encoder/" + text]
    for component in ("vae", "unet"):
        files += [component + "/config.json", component + "/diffusion_pytorch_model" + suffix]
    return Path(snapshot_download(spec["repository"], revision=spec["revision"],
                                  allow_patterns=files, max_workers=2))


class RDDComponent:
    def __init__(self, spec):
        self.spec = spec
        self.latent = PROTOCOL["RDD"]["latent_branch"]
        root = download(spec)
        options = dict(local_files_only=True, use_safetensors=bool(spec["variant"]),
                       torch_dtype=torch.float16)
        if spec["variant"]:
            options["variant"] = spec["variant"]

        def load(cls, sub):
            return cls.from_pretrained(root / sub, **options).eval().requires_grad_(False).cuda()

        self.vae = load(AutoencoderKL, "vae")
        self.unet = load(UNet2DConditionModel, "unet")
        text = load(CLIPTextModel, "text_encoder")
        tokenizer = CLIPTokenizer.from_pretrained(root / "tokenizer", local_files_only=True)
        tokens = tokenizer("", padding="max_length", max_length=tokenizer.model_max_length,
                           truncation=True, return_tensors="pt")
        self.embedding = text(tokens.input_ids.cuda())[0]
        scheduler = DDPMScheduler.from_pretrained(root / "scheduler", local_files_only=True)
        if scheduler.config.prediction_type != "epsilon":
            raise ValueError("Expected an epsilon prediction model.")
        self.step = int(self.latent["timestep_fraction"] * scheduler.config.num_train_timesteps)
        self.alpha = scheduler.alphas_cumprod[self.step].float().cuda()
        self.lpips = lpips.LPIPS(net="vgg").eval().requires_grad_(False).cuda()
        self.cache_key = None

    def encode(self, x):
        return self.vae.encode((pad_eight(x) * 2 - 1).half()).latent_dist.mean

    def decode(self, z):
        return (self.vae.decode(z.half(), return_dict=False)[0] / 2 + 0.5).clamp(0, 1)

    def image_score(self, x):
        cfg = PROTOCOL["RDD"]["image_branch"]

        def difference(pixels):
            h, w = pixels.shape[-2:]
            reconstructed = self.decode(self.encode(pixels))[:, :, :h, :w]
            return self.lpips(pixels, reconstructed.float(), normalize=True).mean().item()

        def blur(pixels):
            return TF.gaussian_blur(pixels, cfg["blur_kernel"], cfg["blur_sigma"])

        rotated = torch.rot90(x, 1, (-2, -1))
        c = cfg["rotation_coefficient"]
        return (difference(x) - difference(blur(x))
                - c * difference(rotated) + c * difference(blur(rotated)))

    def noise_batches(self, source, shape):
        """Use identical paired noise across all variants of a photograph."""
        if self.cache_key == (source, shape):
            return self.noise
        self.noise = []
        for seed in self.latent["seeds"]:
            key = hashlib.sha256(f"rdd-v1:{source}:{seed}".encode()).digest()[:8]
            rng = torch.Generator("cpu").manual_seed(int.from_bytes(key, "little"))
            draws = torch.randn((self.latent["noise_samples_per_seed"], *shape), generator=rng).cuda()
            batches = []
            for eps in draws.split(self.latent["noise_batch_size"]):
                pair = [eps, torch.rot90(eps, 1, (-2, -1))]
                batches.append([(n, self.decode(n / self.vae.config.scaling_factor)) for n in pair])
            self.noise.append(batches)
        self.cache_key = source, shape
        return self.noise

    def latent_scores(self, x, source):
        h, w = x.shape[-2:]
        size = tuple(max(8, round(d * self.spec["latent_long_edge"] / max(h, w))) for d in (h, w))
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=True)
        scale = self.vae.config.scaling_factor
        z = self.encode(x) * scale
        inputs = (z, torch.rot90(z, 1, (-2, -1)))
        scores = []
        for batches in self.noise_batches(source, z.shape[1:]):
            errors = [[], []]
            for pair in batches:
                for j, (eps, target) in enumerate(pair):
                    noisy = self.alpha.sqrt() * inputs[j].float() + (1 - self.alpha).sqrt() * eps
                    embedding = self.embedding.expand(len(eps), -1, -1)
                    prediction = self.unet(noisy.half(), self.step, encoder_hidden_states=embedding,
                                           return_dict=False)[0]
                    delta = self.decode(prediction / scale).float() - target.float()
                    errors[j].extend(delta.square().mean((1, 2, 3)).sqrt().cpu().tolist())
            scores.append(float(np.mean(errors[1]) - np.mean(errors[0])))
        return scores

    @torch.inference_mode()
    def __call__(self, image, source):
        x = image_tensor(image)
        return {"image": self.image_score(x), "latent": self.latent_scores(x, source)}
