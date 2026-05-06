from __future__ import annotations

import argparse

import torch

from ssa_slm import ByteTokenizer, SSASLM, SSASLMConfig


def build_demo_model() -> SSASLM:
    config = SSASLMConfig(
        vocab_size=258,
        max_seq_len=512,
        d_model=128,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        d_ff=256,
        local_window=64,
        block_size=32,
        summary_tokens_per_block=2,
        global_memory_tokens=8,
        routed_blocks_k=2,
        mixer_interval=2,
        image_patch_size=8,
        max_image_patches=16,
        audio_feature_dim=16,
        max_audio_tokens=12,
    )
    return SSASLM(config)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, default="hello from neo")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--with-image", action="store_true")
    parser.add_argument("--with-audio", action="store_true")
    args = parser.parse_args()

    tokenizer = ByteTokenizer()
    model = build_demo_model()
    input_ids = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long)

    images = torch.randn(1, 3, 32, 32) if args.with_image else None
    audio_features = torch.randn(1, 10, 16) if args.with_audio else None

    output_ids = model.generate(
        input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        do_sample=args.sample,
        images=images,
        audio_features=audio_features,
    )
    print(tokenizer.decode(output_ids[0].tolist(), skip_special_tokens=True))


if __name__ == "__main__":
    main()
