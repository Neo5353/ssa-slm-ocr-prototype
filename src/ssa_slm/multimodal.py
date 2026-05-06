from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import SSASLMConfig


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(out_ch)
        self.norm2 = nn.BatchNorm2d(out_ch)
        self.skip = None
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.skip is None else self.skip(x)
        x = F.gelu(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        x = F.gelu(x + residual)
        return x


class VisionPatchAdapter(nn.Module):
    def __init__(self, config: SSASLMConfig):
        super().__init__()
        self.config = config
        hidden = max(config.d_model // 4, 32)
        hidden2 = max(config.d_model // 2, 64)
        self.stem = nn.Sequential(
            nn.Conv2d(config.image_channels, hidden, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
        )
        self.block1 = ConvBlock(hidden, hidden, stride=1)
        self.block2 = ConvBlock(hidden, hidden2, stride=2)
        self.block3 = ConvBlock(hidden2, config.d_model, stride=2)
        self.norm = nn.LayerNorm(config.d_model)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.stem(images)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = x.flatten(2).transpose(1, 2)
        if x.size(1) > self.config.max_image_patches:
            x = x[:, : self.config.max_image_patches, :]
        return self.norm(x)


class PretrainedVisionAdapter(nn.Module):
    def __init__(self, config: SSASLMConfig):
        super().__init__()
        self.config = config
        if not config.pretrained_vision_backbone:
            raise ValueError("pretrained_vision_backbone is required")

        try:
            from transformers import AutoModel, AutoConfig, VisionEncoderDecoderModel
        except ImportError as e:
            raise ImportError(
                "transformers is required for pretrained vision backbones; install it with `pip install transformers sentencepiece safetensors`"
            ) from e

        model_name = config.pretrained_vision_backbone
        try:
            if "trocr" in model_name.lower():
                backbone = VisionEncoderDecoderModel.from_pretrained(model_name).encoder
                hidden_size = backbone.config.hidden_size
            else:
                backbone_config = AutoConfig.from_pretrained(model_name)
                backbone = AutoModel.from_pretrained(model_name, config=backbone_config)
                hidden_size = backbone_config.hidden_size
        except Exception:
            backbone_config = AutoConfig.from_pretrained(model_name)
            backbone = AutoModel.from_pretrained(model_name, config=backbone_config)
            hidden_size = backbone_config.hidden_size

        self.backbone = backbone
        self.proj = nn.Linear(hidden_size, config.d_model, bias=False)
        self.norm = nn.LayerNorm(config.d_model)
        self.output_tokens = min(config.pretrained_vision_output_tokens, config.max_image_patches)
        self.backbone_image_size = int(getattr(backbone.config, "image_size", config.pretrained_vision_image_size))

        self.register_buffer("pixel_mean", torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("pixel_std", torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

        if config.freeze_pretrained_vision:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        target_size = self.backbone_image_size or self.config.pretrained_vision_image_size
        x = F.interpolate(images, size=(target_size, target_size), mode="bilinear", align_corners=False)
        x = (x - self.pixel_mean.to(dtype=x.dtype, device=x.device)) / self.pixel_std.to(dtype=x.dtype, device=x.device)

        try:
            outputs = self.backbone(pixel_values=x, interpolate_pos_encoding=True)
        except TypeError:
            outputs = self.backbone(pixel_values=x)
        tokens = outputs.last_hidden_state
        if tokens.size(1) > self.output_tokens:
            stride = max(tokens.size(1) // self.output_tokens, 1)
            tokens = tokens[:, ::stride, :][:, : self.output_tokens, :]
        tokens = self.proj(tokens)
        return self.norm(tokens)


class AudioFeatureAdapter(nn.Module):
    def __init__(self, config: SSASLMConfig):
        super().__init__()
        self.config = config
        self.proj = nn.Linear(config.audio_feature_dim, config.d_model, bias=False)
        self.norm = nn.LayerNorm(config.d_model)

    def forward(self, audio_features: torch.Tensor) -> torch.Tensor:
        x = self.proj(audio_features)
        if x.size(1) > self.config.max_audio_tokens:
            x = x[:, : self.config.max_audio_tokens, :]
        return self.norm(x)


class ModalityTypeEmbedding(nn.Module):
    def __init__(self, config: SSASLMConfig):
        super().__init__()
        self.embed = nn.Embedding(config.modality_type_vocab_size, config.d_model)

    def forward(self, token_count: int, modality_id: int, device: torch.device) -> torch.Tensor:
        ids = torch.full((1, token_count), modality_id, dtype=torch.long, device=device)
        return self.embed(ids)


def build_multimodal_prefix(
    text_embeddings: torch.Tensor,
    modality_embedder: ModalityTypeEmbedding,
    image_adapter: Optional[VisionPatchAdapter] = None,
    audio_adapter: Optional[AudioFeatureAdapter] = None,
    images: Optional[torch.Tensor] = None,
    audio_features: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, int]:
    device = text_embeddings.device
    batch_size = text_embeddings.size(0)
    prefixes = []

    if images is not None and image_adapter is not None:
        image_tokens = image_adapter(images.to(device))
        image_tokens = image_tokens + modality_embedder(image_tokens.size(1), 1, device)
        prefixes.append(image_tokens)

    if audio_features is not None and audio_adapter is not None:
        audio_tokens = audio_adapter(audio_features.to(device))
        audio_tokens = audio_tokens + modality_embedder(audio_tokens.size(1), 2, device)
        prefixes.append(audio_tokens)

    if prefixes:
        prefix = torch.cat(prefixes, dim=1)
        if prefix.size(0) != batch_size:
            raise ValueError("modality batch size must match text batch size")
        return prefix, prefix.size(1)

    return text_embeddings.new_zeros(batch_size, 0, text_embeddings.size(-1)), 0
