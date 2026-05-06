from __future__ import annotations

import argparse

import torch

from ssa_slm import ByteTokenizer, SSASLM, SSASLMConfig, resolve_device
from ssa_slm.data import SyntheticOCRDataset, pil_to_tensor


def load_model(path: str, device: torch.device) -> SSASLM:
    ckpt = torch.load(path, map_location=device)
    config = SSASLMConfig(**ckpt["config"])
    model = SSASLM(config)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    device = resolve_device(args.device)
    tokenizer = ByteTokenizer()
    ds = SyntheticOCRDataset(tokenizer, size=args.samples, image_size=128, seed=args.seed)
    model = load_model(args.checkpoint, device)
    image_size = model.config.pretrained_vision_image_size if model.config.pretrained_vision_backbone else 128

    for i in range(args.samples):
        sample = ds[i]
        prompt_ids = torch.tensor([tokenizer.encode(sample.prompt)], dtype=torch.long, device=device)
        image = pil_to_tensor(sample.image, size=image_size).unsqueeze(0).to(device)
        out = model.generate(prompt_ids, max_new_tokens=160, do_sample=False, images=image, eos_token_id=tokenizer.eos_token_id)
        text = tokenizer.decode(out[0].tolist()[len(prompt_ids[0]):])
        print("--- sample", i + 1)
        print("prompt:", sample.prompt.strip())
        print("target:")
        print(sample.target)
        print("pred:")
        print(text.strip())


if __name__ == "__main__":
    main()
