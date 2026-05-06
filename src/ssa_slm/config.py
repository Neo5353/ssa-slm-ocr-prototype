from dataclasses import dataclass
from typing import Optional


@dataclass
class SSASLMConfig:
    vocab_size: int = 50257
    max_seq_len: int = 32768
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int = 4
    d_ff: int = 3072
    dropout: float = 0.0
    rope_base: float = 10000.0
    local_window: int = 1024
    block_size: int = 128
    summary_tokens_per_block: int = 2
    global_memory_tokens: int = 64
    routed_blocks_k: int = 4
    mixer_interval: int = 6
    norm_eps: float = 1e-5
    use_image_adapter: bool = True
    image_channels: int = 3
    image_patch_size: int = 16
    max_image_patches: int = 256
    pretrained_vision_backbone: Optional[str] = None
    pretrained_vision_output_tokens: int = 64
    pretrained_vision_image_size: int = 224
    freeze_pretrained_vision: bool = True
    use_vision_cross_attention: bool = False
    vision_cross_attention_every_n: int = 2
    use_audio_adapter: bool = True
    audio_feature_dim: int = 80
    max_audio_tokens: int = 256
    modality_type_vocab_size: int = 3

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"
        return self.d_model // self.n_heads

    @property
    def n_blocks(self) -> int:
        return self.max_seq_len // self.block_size
