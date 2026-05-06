from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import SSASLMConfig
from .sparse_mask import build_sparse_attention_mask


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos()[None, None, :, :], emb.sin()[None, None, :, :]


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos) + (rotate_half(x) * sin)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class SparseCausalSelfAttention(nn.Module):
    def __init__(self, config: SSASLMConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim ** -0.5
        self.is_mixer = (layer_idx + 1) % config.mixer_interval == 0

        self.q_proj = nn.Linear(config.d_model, config.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_heads * self.head_dim, config.d_model, bias=False)

        self.summary_proj = nn.Linear(
            config.d_model,
            config.summary_tokens_per_block * config.d_model,
            bias=False,
        )
        self.summary_k_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.summary_v_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)

        self.memory_k_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.memory_v_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.memory_update = nn.Linear(config.d_model, config.d_model, bias=False)

        self.router_q = nn.Linear(config.d_model, config.d_model, bias=False)
        self.router_k = nn.Linear(config.d_model, config.d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim, base=config.rope_base)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_kv_heads == self.n_heads:
            return x
        repeat_factor = self.n_heads // self.n_kv_heads
        return x.repeat_interleave(repeat_factor, dim=1)

    def _reshape_q(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

    def _reshape_kv(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

    def _compute_block_summaries(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t, d = x.shape
        bs = self.config.block_size
        st = self.config.summary_tokens_per_block
        blocks = []
        base_summaries = []
        for start in range(0, t, bs):
            block = x[:, start : start + bs]
            base = block.mean(dim=1)
            base_summaries.append(base)
            summary_tokens = self.summary_proj(base).view(b, st, d)
            blocks.append(summary_tokens)

        summary_tokens = torch.cat(blocks, dim=1) if blocks else x.new_zeros(b, 0, d)
        base_summaries = torch.stack(base_summaries, dim=1) if base_summaries else x.new_zeros(b, 0, d)

        q = F.normalize(self.router_q(base_summaries), dim=-1)
        k = F.normalize(self.router_k(base_summaries), dim=-1)
        routing_scores = (
            torch.matmul(q, k.transpose(-1, -2)) if base_summaries.size(1) > 0 else x.new_zeros(b, 0, 0)
        )
        return summary_tokens, base_summaries, routing_scores

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        prefix_length: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, t, _ = x.shape

        summary_tokens, base_summaries, routing_scores = self._compute_block_summaries(x)

        q = self._reshape_q(self.q_proj(x))
        token_k = self._repeat_kv(self._reshape_kv(self.k_proj(x)))
        token_v = self._repeat_kv(self._reshape_kv(self.v_proj(x)))

        cos, sin = self.rope(t, x.device)
        q = apply_rope(q, cos, sin)
        token_k = apply_rope(token_k, cos, sin)

        summary_k = self._repeat_kv(self._reshape_kv(self.summary_k_proj(summary_tokens)))
        summary_v = self._repeat_kv(self._reshape_kv(self.summary_v_proj(summary_tokens)))
        memory_k = self._repeat_kv(self._reshape_kv(self.memory_k_proj(memory)))
        memory_v = self._repeat_kv(self._reshape_kv(self.memory_v_proj(memory)))

        all_k = torch.cat([token_k, summary_k, memory_k], dim=2)
        all_v = torch.cat([token_v, summary_v, memory_v], dim=2)
        attn_scores = torch.matmul(q, all_k.transpose(-1, -2)) * self.scale

        masks = []
        for batch_idx in range(b):
            mask = build_sparse_attention_mask(
                seq_len=t,
                local_window=self.config.local_window,
                block_size=self.config.block_size,
                summary_tokens_per_block=self.config.summary_tokens_per_block,
                routed_blocks_k=self.config.routed_blocks_k,
                routing_scores=routing_scores[batch_idx] if routing_scores.numel() > 0 else None,
                mixer_mode=self.is_mixer,
                global_memory_tokens=self.config.global_memory_tokens,
                device=x.device,
                prefix_length=prefix_length,
            )
            masks.append(mask)
        sparse_mask = torch.stack(masks, dim=0)

        attn_scores = attn_scores.masked_fill(~sparse_mask.unsqueeze(1), float("-inf"))

        if attention_mask is not None:
            attn_scores[:, :, :, :t] = attn_scores[:, :, :, :t] + attention_mask

        attn = F.softmax(attn_scores, dim=-1)
        attn_out = torch.matmul(attn, all_v)
        attn_out = attn_out.transpose(1, 2).contiguous().view(b, t, -1)
        token_out = self.o_proj(attn_out)

        if base_summaries.size(1) > 0:
            pooled_summary = base_summaries.mean(dim=1, keepdim=True)
            updated_memory = memory + self.memory_update(pooled_summary)
        else:
            updated_memory = memory

        return token_out, updated_memory


class CrossAttention(nn.Module):
    def __init__(self, config: SSASLMConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim ** -0.5
        self.q_proj = nn.Linear(config.d_model, config.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(config.n_heads * self.head_dim, config.d_model, bias=False)

    def _reshape_q(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

    def _reshape_kv(self, x: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_kv_heads == self.n_heads:
            return x
        repeat_factor = self.n_heads // self.n_kv_heads
        return x.repeat_interleave(repeat_factor, dim=1)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        q = self._reshape_q(self.q_proj(x))
        k = self._repeat_kv(self._reshape_kv(self.k_proj(context)))
        v = self._repeat_kv(self._reshape_kv(self.v_proj(context)))
        attn = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(x.size(0), x.size(1), -1)
        return self.o_proj(out)


class DecoderBlock(nn.Module):
    def __init__(self, config: SSASLMConfig, layer_idx: int):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.cross_attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = SparseCausalSelfAttention(config, layer_idx=layer_idx)
        self.use_cross_attn = config.use_vision_cross_attention and ((layer_idx + 1) % max(config.vision_cross_attention_every_n, 1) == 0)
        self.cross_attn = CrossAttention(config) if self.use_cross_attn else None
        self.cross_gate = nn.Parameter(torch.tensor(0.0)) if self.use_cross_attn else None
        self.ffn = SwiGLU(config.d_model, config.d_ff)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        vision_tokens: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        prefix_length: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_out, memory = self.attn(
            self.attn_norm(x),
            memory=memory,
            attention_mask=attention_mask,
            prefix_length=prefix_length,
        )
        x = x + attn_out
        if self.cross_attn is not None and vision_tokens is not None and vision_tokens.size(1) > 0:
            x = x + torch.tanh(self.cross_gate) * self.cross_attn(self.cross_attn_norm(x), vision_tokens)
        x = x + self.ffn(self.ffn_norm(x))
        return x, memory
