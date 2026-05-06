from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader
from tqdm import tqdm

from ssa_slm import ByteTokenizer, SSASLM, SSASLMConfig, resolve_device
from ssa_slm.data import ManifestOCRDataset, SyntheticOCRDataset, collate_ocr


def evaluate(model: SSASLM, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            images = batch["images"].to(device)
            logits = model(input_ids, images=images)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
            losses.append(loss.item())
    return sum(losses) / max(len(losses), 1)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", type=str, default="artifacts/ocr_slm")
    p.add_argument("--train-samples", type=int, default=1200)
    p.add_argument("--val-samples", type=int, default=200)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--image-size", type=int, default=128)
    p.add_argument("--max-seq-len", type=int, default=320)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--d-model", type=int, default=192)
    p.add_argument("--n-layers", type=int, default=6)
    p.add_argument("--n-heads", type=int, default=6)
    p.add_argument("--n-kv-heads", type=int, default=2)
    p.add_argument("--d-ff", type=int, default=768)
    p.add_argument("--real-manifest", type=str, default="")
    p.add_argument("--pretrained-vision-backbone", type=str, default="")
    p.add_argument("--pretrained-vision-image-size", type=int, default=224)
    p.add_argument("--pretrained-vision-output-tokens", type=int, default=64)
    p.add_argument("--freeze-pretrained-vision", action="store_true")
    p.add_argument("--use-vision-cross-attention", action="store_true")
    p.add_argument("--vision-cross-attention-every-n", type=int, default=2)
    p.add_argument("--accum-steps", type=int, default=1)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--synthetic-style", choices=["mixed", "transcript", "templated"], default="mixed")
    p.add_argument("--prompt-style", choices=["minimal", "typed"], default="minimal")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    tokenizer = ByteTokenizer()
    config = SSASLMConfig(
        vocab_size=tokenizer.vocab_size,
        max_seq_len=args.max_seq_len,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        d_ff=args.d_ff,
        local_window=96,
        block_size=32,
        summary_tokens_per_block=2,
        global_memory_tokens=16,
        routed_blocks_k=2,
        mixer_interval=3,
        image_patch_size=8,
        max_image_patches=64,
        pretrained_vision_backbone=args.pretrained_vision_backbone or None,
        pretrained_vision_output_tokens=args.pretrained_vision_output_tokens,
        pretrained_vision_image_size=args.pretrained_vision_image_size,
        freeze_pretrained_vision=args.freeze_pretrained_vision,
        use_vision_cross_attention=args.use_vision_cross_attention,
        vision_cross_attention_every_n=args.vision_cross_attention_every_n,
        audio_feature_dim=16,
        max_audio_tokens=12,
    )
    model = SSASLM(config).to(device)

    train_ds = SyntheticOCRDataset(
        tokenizer,
        size=args.train_samples,
        image_size=args.image_size,
        seed=args.seed,
        synthetic_style=args.synthetic_style,
        prompt_style=args.prompt_style,
    )
    val_ds = SyntheticOCRDataset(
        tokenizer,
        size=args.val_samples,
        image_size=args.image_size,
        seed=args.seed + 1,
        synthetic_style=args.synthetic_style,
        prompt_style=args.prompt_style,
    )

    if args.real_manifest:
        real_ds = ManifestOCRDataset(
            args.real_manifest,
            image_size=args.image_size,
            augment=True,
            seed=args.seed,
            prompt_style=args.prompt_style,
        )
        train_ds = ConcatDataset([train_ds, real_ds])

    text_budget = max(args.max_seq_len - 64, 32)
    collate = lambda batch: collate_ocr(batch, tokenizer, image_size=args.image_size, max_seq_len=text_budget)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_val = float("inf")
    history = []

    for epoch in range(args.epochs):
        model.train()
        prog = tqdm(train_loader, desc=f"epoch {epoch+1}/{args.epochs}")
        optim.zero_grad()
        for step_idx, batch in enumerate(prog, start=1):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            images = batch["images"].to(device)
            logits = model(input_ids, images=images)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=-100)
            step_loss = loss / max(args.accum_steps, 1)
            step_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if step_idx % max(args.accum_steps, 1) == 0:
                optim.step()
                optim.zero_grad()
            prog.set_postfix(loss=f"{loss.item():.4f}")

        if len(train_loader) % max(args.accum_steps, 1) != 0:
            optim.step()
            optim.zero_grad()

        val_loss = evaluate(model, val_loader, device)
        history.append({"epoch": epoch + 1, "val_loss": val_loss})
        if val_loss < best_val:
            best_val = val_loss
            torch.save({"model_state": model.state_dict(), "config": model.get_config_dict(), "tokenizer": {"type": "byte", "vocab_size": tokenizer.vocab_size}, "history": history}, outdir / "best.pt")
        print(f"epoch={epoch+1} val_loss={val_loss:.4f}")

    with open(outdir / "history.json", "w") as f:
        json.dump(history, f, indent=2)


if __name__ == "__main__":
    main()
