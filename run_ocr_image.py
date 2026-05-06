from __future__ import annotations

import argparse

import torch
from PIL import Image

from ssa_slm import ByteTokenizer, load_ssa_slm_checkpoint, resolve_device
from ssa_slm.data import pil_to_tensor


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--image", type=str, required=True)
    p.add_argument("--prompt", type=str, default="ocr document:\n")
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    device = resolve_device(args.device)
    tokenizer = ByteTokenizer()
    model = load_ssa_slm_checkpoint(args.checkpoint, device=device)
    image = Image.open(args.image).convert("RGB")
    image_tensor = pil_to_tensor(image, size=model.config.pretrained_vision_image_size if model.config.pretrained_vision_backbone else 128).unsqueeze(0).to(device)
    input_ids = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long, device=device)
    output = model.generate(
        input_ids,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        images=image_tensor,
        eos_token_id=tokenizer.eos_token_id,
    )
    text = tokenizer.decode(output[0].tolist()[len(input_ids[0]):]).strip()
    print(text)


if __name__ == "__main__":
    main()
