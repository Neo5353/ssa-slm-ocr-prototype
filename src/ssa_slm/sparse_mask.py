from __future__ import annotations

from typing import Optional

import torch


def _causal_local_mask(seq_len: int, local_window: int, device: torch.device) -> torch.Tensor:
    idx = torch.arange(seq_len, device=device)
    q = idx[:, None]
    k = idx[None, :]
    return (k <= q) & (k >= (q - local_window + 1))


def build_sparse_attention_mask(
    seq_len: int,
    local_window: int,
    block_size: int,
    summary_tokens_per_block: int,
    routed_blocks_k: int,
    routing_scores: Optional[torch.Tensor],
    mixer_mode: bool,
    global_memory_tokens: int,
    device: torch.device,
    prefix_length: int = 0,
) -> torch.Tensor:
    token_mask = _causal_local_mask(seq_len, local_window, device)
    n_blocks = (seq_len + block_size - 1) // block_size
    n_summary_tokens = n_blocks * summary_tokens_per_block
    total_kv = seq_len + n_summary_tokens + global_memory_tokens

    mask = torch.zeros(seq_len, total_kv, dtype=torch.bool, device=device)
    mask[:, :seq_len] = token_mask

    if prefix_length > 0:
        prefix_length = min(prefix_length, seq_len)
        mask[:, :prefix_length] = True

    summary_offset = seq_len
    memory_offset = seq_len + n_summary_tokens

    if global_memory_tokens > 0:
        mask[:, memory_offset:] = True

    for token_idx in range(seq_len):
        query_block = token_idx // block_size
        allowed_blocks = set()

        for block_idx in range(max(0, query_block - 2), query_block):
            allowed_blocks.add(block_idx)

        if mixer_mode:
            for block_idx in range(query_block):
                allowed_blocks.add(block_idx)
        elif routing_scores is not None and query_block > 0:
            past_scores = routing_scores[query_block, :query_block]
            if past_scores.numel() > 0:
                topk = min(routed_blocks_k, past_scores.numel())
                for idx in torch.topk(past_scores, k=topk).indices.tolist():
                    allowed_blocks.add(int(idx))

        for block_idx in allowed_blocks:
            start = summary_offset + block_idx * summary_tokens_per_block
            end = start + summary_tokens_per_block
            mask[token_idx, start:end] = True

    return mask
