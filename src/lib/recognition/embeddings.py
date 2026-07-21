from __future__ import annotations

from pathlib import Path

import cv2
from PIL import Image


class ViTFaceEmbedder:
    def __init__(
        self,
        model_name: str = "vit_base_patch16_224",
        checkpoint_path: str | Path | None = None,
        image_size: int = 224,
        pretrained: bool = False,
        device: str | None = None,
    ) -> None:
        import timm
        import torch
        import torch.nn.functional as torch_f
        from torchvision import transforms

        self.torch = torch
        self.functional = torch_f
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        resolved_checkpoint = Path(checkpoint_path) if checkpoint_path else None
        effective_pretrained = pretrained and not (resolved_checkpoint and resolved_checkpoint.exists())

        self.model = timm.create_model(
            model_name,
            pretrained=effective_pretrained,
            num_classes=0,
            global_pool="avg",
        )

        if resolved_checkpoint and resolved_checkpoint.exists():
            checkpoint = torch.load(resolved_checkpoint, map_location=self.device, weights_only=False)
            if hasattr(checkpoint, "state_dict"):
                state_dict = checkpoint.state_dict()
            elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
                state_dict = checkpoint["model_state_dict"]
            else:
                state_dict = checkpoint
            self.model.load_state_dict(state_dict, strict=False)

        self.model.to(self.device)
        self.model.eval()
        self.transform = transforms.Compose(
            [
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225],
                ),
            ]
        )

    def extract(self, face_image_bgr) -> list[float]:
        image = Image.fromarray(cv2.cvtColor(face_image_bgr, cv2.COLOR_BGR2RGB))
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with self.torch.inference_mode():
            embedding = self.model(tensor)
            embedding = self.functional.normalize(embedding, dim=1)
        return embedding.squeeze(0).cpu().tolist()


class FacenetPytorchEmbedder:
    def __init__(
        self,
        image_size: int = 160,
        device: str | None = None,
        checkpoint_path: str | Path | None = None,
    ) -> None:
        import torch
        import torch.nn.functional as torch_f
        from facenet_pytorch import InceptionResnetV1
        from torchvision import transforms

        self.torch = torch
        self.functional = torch_f
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        resolved_checkpoint = Path(checkpoint_path) if checkpoint_path else None

        if resolved_checkpoint and resolved_checkpoint.exists():
            # Modelo cacheado localmente (convencion models/ del template): no depende de internet.
            self.model = InceptionResnetV1(pretrained=None, classify=False)
            state_dict = torch.load(resolved_checkpoint, map_location=self.device, weights_only=True)
            # strict=False: el checkpoint trae la capa "logits" del clasificador de VGGFace2, que no existe aca.
            self.model.load_state_dict(state_dict, strict=False)
        else:
            # Primer uso: baja los pesos de VGGFace2 y los deja cacheados en models/.
            self.model = InceptionResnetV1(pretrained="vggface2")
            if resolved_checkpoint:
                resolved_checkpoint.parent.mkdir(parents=True, exist_ok=True)
                torch.save(self.model.state_dict(), resolved_checkpoint)

        self.model = self.model.eval().to(self.device)
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Lambda(lambda tensor: (tensor * 255.0 - 127.5) / 128.0),
            ]
        )

    def extract(self, face_image_bgr) -> list[float]:
        image = Image.fromarray(cv2.cvtColor(face_image_bgr, cv2.COLOR_BGR2RGB))
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with self.torch.inference_mode():
            embedding = self.model(tensor)
            embedding = self.functional.normalize(embedding, dim=1)
        return embedding.squeeze(0).cpu().tolist()


def build_embedder(
    backend: str = "facenet_pytorch",
    model_name: str = "vit_base_patch16_224",
    checkpoint_path: str | Path | None = None,
    image_size: int = 224,
    pretrained: bool = False,
):
    if backend == "timm_vit":
        return ViTFaceEmbedder(
            model_name=model_name,
            checkpoint_path=checkpoint_path,
            image_size=image_size,
            pretrained=pretrained,
        )

    return FacenetPytorchEmbedder(image_size=160, checkpoint_path=checkpoint_path)
