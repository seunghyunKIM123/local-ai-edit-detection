"""Full-image RIGID and sliding-window reconstruction consistency."""
import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

from .autoencoders import load_autoencoder, reconstruct
from .benchmark import PROTOCOL, digest
from .windows import boxes, local_scores


def load_backbone():
    cfg = PROTOCOL["RIGID"]
    # Use the same code revision for both methods. An offline cache may be supplied.
    source = os.environ.get("DINOV2_SOURCE")
    if source:
        model = torch.hub.load(source, cfg["backbone"], source="local", pretrained=False)
    else:
        repo = f"{cfg['backbone_repository']}:{cfg['backbone_revision']}"
        model = torch.hub.load(repo, cfg["backbone"], pretrained=False,
                               trust_repo=True, skip_validation=True)
    path = Path(os.getenv("DINOV2_CHECKPOINT", str(
        Path(torch.hub.get_dir()) / "checkpoints" / cfg["checkpoint_url"].split("/")[-1])))
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(cfg["checkpoint_url"], str(path),
                                       hash_prefix=cfg["checkpoint_sha256"])
    if digest(path) != cfg["checkpoint_sha256"]:
        raise ValueError("DINOv2 checkpoint checksum mismatch.")
    weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(weights, strict=True)
    return model.eval().requires_grad_(False).float().cuda()


class DinoDetectors:
    def __init__(self):
        self.model = load_backbone()
        self.rigid = PROTOCOL["RIGID"]
        self.local = PROTOCOL["local_consistency"]
        self.aes = [load_autoencoder(self.local["models"][name]) for name in self.local["VAE_order"]]
        self.convert = transforms.Compose([transforms.ToTensor(),
            transforms.Normalize(self.rigid["mean"], self.rigid["std"])])
        self.resize = transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR,
                                        antialias=True)

    def rigid_score(self, image, sample_id):
        x = self.convert(self.resize(image)).unsqueeze(0).cuda()
        key = f"rigid-v1:{sample_id}:{self.rigid['primary_seed']}"
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little") % (2**63 - 1)
        rng = torch.Generator(device=x.device).manual_seed(seed)
        noise = torch.randn(x.shape, device=x.device, generator=rng)
        perturbed = x + self.rigid["noise_intensity"] * noise
        return 1.0 - F.cosine_similarity(self.model(x), self.model(perturbed), dim=-1).item()

    def features(self, image, windows):
        geometry = self.local["geometry"]
        size, batch_size = geometry["native_crop_size"], geometry["batch_size"]
        pixels = np.pad(np.asarray(image), ((0, max(0, size - image.height)),
                        (0, max(0, size - image.width)), (0, 0)), mode="edge")
        features = []
        for start in range(0, len(windows), batch_size):
            crops = [self.convert(Image.fromarray(pixels[t:b, l:r]))
                     for l, t, r, b in windows[start:start + batch_size]]
            batch = torch.stack(crops).cuda()
            layer = self.model.get_intermediate_layers(batch, n=[15], norm=False,
                                                       return_class_token=True)[0]
            features.append(layer[1])
        return torch.cat(features)

    @torch.inference_mode()
    def __call__(self, image, sample_id):
        # Match the numerical settings of the separate VAE and feature passes.
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False
        recon = [reconstruct(ae, image, self.local["reconstruction_seed"], local=True)
                 for ae in self.aes]
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        windows = boxes(image.width, image.height)
        x = self.features(image, windows)
        distances = [1 - F.cosine_similarity(x, self.features(y, windows), dim=-1) for y in recon]
        result = local_scores(torch.stack(distances).cpu().numpy())
        result["RIGID"] = self.rigid_score(image, sample_id)
        return result
