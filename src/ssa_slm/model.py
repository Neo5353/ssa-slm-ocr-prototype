from __future__ import annotations

from dataclasses import asdict
from typing import Optional

import torch
import torch.nn as nn

from .config import SSASLMConfig
from .modules import DecoderBlock, RMSNorm
from .multimodal import AudioFeatureAdapter, ModalityTypeEmbedding, PretrainedVisionAdapter, VisionPatchAdapter, build_multimodal_prefix


class SSASLM(nn.Module):
    def __init__(self, config: SSASLMConfig):
        super().__init__()
        self.config = config

        self.token_embed = nn.Embedding(config.vocab_size, config.d_model)
        self.modality_embed = ModalityTypeEmbedding(config)
        if config.use_image_adapter:
            self.image_adapter = (
                PretrainedVisionAdapter(config)
                if config.pretrained_vision_backbone
                else VisionPatchAdapter(config)
            )
        else:
            self.image_adapter = None
        self.audio_adapter = AudioFeatureAdapter(config) if config.use_audio_adapter else None
        self.global_memory = nn.Parameter(
            torch.randn(config.global_memory_tokens, config.d_model) * 0.02
        )
        self.layers = nn.ModuleList(
            [DecoderBlock(config, layer_idx=i) for i in range(config.n_layers)]
        )
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_embed.weight

    def _embed_inputs(
        self,
        input_ids: torch.Tensor,
        images: Optional[torch.Tensor] = None,
        audio_features: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, int, int, Optional[torch.Tensor]]:
        text_embeddings = self.token_embed(input_ids)
        text_embeddings = text_embeddings + self.modality_embed(text_embeddings.size(1), 0, text_embeddings.device)

        vision_tokens = None
        if images is not None and self.image_adapter is not None:
            vision_tokens = self.image_adapter(images.to(text_embeddings.device))
            vision_tokens = vision_tokens + self.modality_embed(vision_tokens.size(1), 1, text_embeddings.device)

        if self.config.use_vision_cross_attention:
            prefix, prefix_length = build_multimodal_prefix(
                text_embeddings=text_embeddings,
                modality_embedder=self.modality_embed,
                image_adapter=None,
                audio_adapter=self.audio_adapter,
                images=None,
                audio_features=audio_features,
            )
        else:
            prefix, prefix_length = build_multimodal_prefix(
                text_embeddings=text_embeddings,
                modality_embedder=self.modality_embed,
                image_adapter=self.image_adapter,
                audio_adapter=self.audio_adapter,
                images=images,
                audio_features=audio_features,
            )
        full_embeddings = torch.cat([prefix, text_embeddings], dim=1)
        return full_embeddings, prefix_length, text_embeddings.size(1), vision_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        images: Optional[torch.Tensor] = None,
        audio_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x, prefix_length, text_length, vision_tokens = self._embed_inputs(
            input_ids,
            images=images,
            audio_features=audio_features,
        )
        if x.size(1) > self.config.max_seq_len:
            raise ValueError(
                f"combined input length {x.size(1)} exceeds max_seq_len={self.config.max_seq_len}"
            )

        batch_size = x.size(0)
        memory = self.global_memory.unsqueeze(0).expand(batch_size, -1, -1)

        for layer in self.layers:
            x, memory = layer(
                x,
                memory=memory,
                vision_tokens=vision_tokens,
                attention_mask=attention_mask,
                prefix_length=prefix_length,
            )

        x = self.norm(x)
        logits = self.lm_head(x)
        return logits[:, -text_length:, :]

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        do_sample: bool = True,
        eos_token_id: Optional[int] = None,
        images: Optional[torch.Tensor] = None,
        audio_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self.eval()
        generated = input_ids

        for _ in range(max_new_tokens):
            idx_cond = generated[:, -self.config.max_seq_len :]
            logits = self(
                idx_cond,
                images=images,
                audio_features=audio_features,
            )
            next_token_logits = logits[:, -1, :]

            if temperature <= 0:
                raise ValueError("temperature must be > 0")
            next_token_logits = next_token_logits / temperature

            if top_k is not None:
                k = min(top_k, next_token_logits.size(-1))
                values, _ = torch.topk(next_token_logits, k)
                next_token_logits[next_token_logits < values[:, [-1]]] = float("-inf")

            probs = torch.softmax(next_token_logits, dim=-1)
            if do_sample:
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(probs, dim=-1, keepdim=True)

            generated = torch.cat([generated, next_token], dim=1)

            if eos_token_id is not None and torch.all(next_token == eos_token_id):
                break

        return generated

    def get_config_dict(self):
        return asdict(self.config)
