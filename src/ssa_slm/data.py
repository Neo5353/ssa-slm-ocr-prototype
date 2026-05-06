from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from torch.utils.data import Dataset

from .tokenizer import ByteTokenizer


@dataclass
class OCRSample:
    prompt: str
    target: str
    image: Image.Image


class SyntheticOCRDataset(Dataset):
    def __init__(
        self,
        tokenizer: ByteTokenizer,
        size: int,
        image_size: int = 128,
        max_text_len: int = 160,
        seed: int = 0,
        synthetic_style: str = "mixed",
        prompt_style: str = "minimal",
    ):
        self.tokenizer = tokenizer
        self.size = size
        self.image_size = image_size
        self.max_text_len = max_text_len
        self.seed = seed
        self.synthetic_style = synthetic_style
        self.prompt_style = prompt_style
        self.font = ImageFont.load_default()

    def __len__(self) -> int:
        return self.size

    def _rand_word(self, rng: random.Random, min_len: int = 3, max_len: int = 8) -> str:
        alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        n = rng.randint(min_len, max_len)
        return "".join(rng.choice(alphabet) for _ in range(n))

    def _make_document_text(self, rng: random.Random) -> str:
        headers = ["INVOICE", "NETWORK REPORT", "SCAN SUMMARY", "CONFIG NOTE", "TOPOLOGY"]
        keys = ["ID", "HOST", "PORT", "VLAN", "LINK", "NOTE", "DATE"]
        lines = [rng.choice(headers)]
        for _ in range(rng.randint(3, 5)):
            prefix = rng.choice(keys)
            value = self._rand_word(rng)
            if prefix == "PORT":
                value = f"{self._rand_word(rng, 2, 4)}:{rng.randint(1,99)}"
            elif prefix in {"VLAN", "ID"}:
                value = f"{self._rand_word(rng, 2, 5)}-{rng.randint(1,999)}"
            lines.append(f"{prefix}: {value}")
        return "\n".join(lines)[: self.max_text_len]

    def _make_transcript_text(self, rng: random.Random) -> str:
        lead_words = [
            "Invoice", "Receipt", "Order", "Account", "Ship", "Billing", "Service", "Reference",
            "Summary", "Payment", "Contact", "Address", "Support", "Ticket", "Report", "Statement",
        ]
        body_words = [
            "approved", "pending", "received", "standard", "priority", "north", "south", "central",
            "unit", "desk", "office", "project", "backup", "review", "client", "vendor", "internal",
            "external", "signed", "amount", "total", "serial", "batch", "route", "schedule",
        ]
        punct = [".", ":", "-", "#", "/"]
        lines = []
        for line_idx in range(rng.randint(3, 6)):
            parts = [rng.choice(lead_words)]
            for _ in range(rng.randint(2, 6)):
                token_type = rng.random()
                if token_type < 0.55:
                    token = rng.choice(body_words)
                elif token_type < 0.78:
                    token = str(rng.randint(1, 9999))
                elif token_type < 0.9:
                    token = self._rand_word(rng, 2, 6)
                else:
                    token = rng.choice(punct)
                parts.append(token)
            line = " ".join(parts)
            line = line.replace(" .", ".").replace(" :", ":").replace(" /", "/").replace(" -", "-")
            if line_idx == 0 and rng.random() < 0.5:
                line = line.upper()
            lines.append(line)
        return "\n".join(lines)[: self.max_text_len]

    def _make_diagram_text(self, rng: random.Random) -> str:
        kinds = ["RTR", "FW", "SW", "DB", "API", "WEB"]
        links = ["HTTPS", "SSH", "BGP", "VLAN20", "VLAN30", "TLS", "OSPF"]
        n1 = rng.choice(kinds) + str(rng.randint(1, 9))
        n2 = rng.choice(kinds) + str(rng.randint(1, 9))
        n3 = rng.choice(kinds) + str(rng.randint(1, 9))
        link1 = rng.choice(links)
        link2 = rng.choice(links)
        return f"{n1} -> {n2} ({link1})\n{n2} -> {n3} ({link2})"

    def _render_document(self, text: str) -> Image.Image:
        img = Image.new("L", (self.image_size, self.image_size), color=248)
        draw = ImageDraw.Draw(img)
        y = 8
        for line in text.split("\n"):
            draw.text((8, y), line, fill=8, font=self.font)
            y += 13
        return img.convert("RGB")

    def _render_diagram(self, text: str) -> Image.Image:
        img = Image.new("L", (self.image_size, self.image_size), color=250)
        draw = ImageDraw.Draw(img)
        nodes = [(20, 24), (64, 64), (100, 24)]
        rows = text.split("\n")
        labels = []
        for row in rows:
            left, rest = row.split(" -> ")
            right, link = rest.split(" (")
            labels.append((left, right, link[:-1]))
        node_labels = [labels[0][0], labels[0][1], labels[-1][1]]
        for (x, y), label in zip(nodes, node_labels):
            draw.rounded_rectangle((x - 13, y - 9, x + 13, y + 9), radius=3, outline=20, width=1)
            draw.text((x - 10, y - 4), label, fill=20, font=self.font)
        for i, (_, _, link) in enumerate(labels):
            x1, y1 = nodes[i]
            x2, y2 = nodes[i + 1]
            draw.line((x1, y1, x2, y2), fill=30, width=2)
            mx, my = (x1 + x2) // 2, (y1 + y2) // 2
            draw.text((mx - 10, my - 8), link, fill=10, font=self.font)
        return img.convert("RGB")

    def _degrade(self, img: Image.Image, rng: random.Random, np_rng: np.random.Generator) -> Image.Image:
        angle = rng.uniform(-30, 30)
        img = img.rotate(angle, expand=False, fillcolor=(255, 255, 255))
        if rng.random() < 0.85:
            img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.8)))
        if rng.random() < 0.6:
            img = ImageOps.autocontrast(img)
        arr = np.array(img).astype(np.float32)
        noise = np_rng.normal(0, rng.uniform(6, 24), arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        img = Image.fromarray(arr)
        if rng.random() < 0.45:
            img = img.resize((self.image_size // 2, self.image_size // 2)).resize((self.image_size, self.image_size))
        return img

    def _prompt_for_kind(self, kind: str) -> str:
        if self.prompt_style == "minimal":
            return "ocr:\n"
        if kind == "diagram":
            return "read network diagram:\n"
        if kind == "transcript":
            return "transcribe document:\n"
        return "ocr document:\n"

    def __getitem__(self, idx: int) -> OCRSample:
        rng = random.Random(self.seed + idx)
        np_rng = np.random.default_rng(self.seed + idx)
        if self.synthetic_style == "templated":
            kind = "document" if rng.random() < 0.65 else "diagram"
        elif self.synthetic_style == "transcript":
            kind = "transcript"
        else:
            roll = rng.random()
            kind = "document" if roll < 0.35 else "diagram" if roll < 0.55 else "transcript"

        if kind == "document":
            target = self._make_document_text(rng)
            base = self._render_document(target)
        elif kind == "diagram":
            target = self._make_diagram_text(rng)
            base = self._render_diagram(target)
        else:
            target = self._make_transcript_text(rng)
            base = self._render_document(target)
        prompt = self._prompt_for_kind(kind)
        image = self._degrade(base, rng, np_rng)
        return OCRSample(prompt=prompt, target=target, image=image)


class ManifestOCRDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        image_size: int = 128,
        augment: bool = True,
        seed: int = 0,
        prompt_style: str = "minimal",
    ):
        self.manifest_path = Path(manifest_path)
        self.rows = [json.loads(line) for line in self.manifest_path.read_text().splitlines() if line.strip()]
        self.image_size = image_size
        self.augment = augment
        self.seed = seed
        self.prompt_style = prompt_style

    def __len__(self) -> int:
        return len(self.rows)

    def _augment(self, image: Image.Image, idx: int) -> Image.Image:
        if not self.augment:
            return image
        rng = random.Random(self.seed + idx)
        np_rng = np.random.default_rng(self.seed + idx)
        angle = rng.uniform(-18, 18)
        image = image.rotate(angle, expand=False, fillcolor=(255, 255, 255))
        if rng.random() < 0.7:
            image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 1.2)))
        arr = np.asarray(image).astype(np.float32)
        arr = np.clip(arr + np_rng.normal(0, rng.uniform(2, 12), arr.shape), 0, 255).astype(np.uint8)
        image = Image.fromarray(arr)
        if rng.random() < 0.35:
            image = image.resize((self.image_size // 2, self.image_size // 2)).resize((self.image_size, self.image_size))
        return image

    def __getitem__(self, idx: int) -> OCRSample:
        row = self.rows[idx]
        image = Image.open(row["image"]).convert("RGB")
        image = self._augment(image, idx)
        prompt = "ocr:\n" if self.prompt_style == "minimal" else row.get("prompt", "ocr document:\n")
        return OCRSample(prompt=prompt, target=row["target"], image=image)


def pil_to_tensor(image: Image.Image, size: Optional[int] = None) -> torch.Tensor:
    if size is not None:
        image = image.resize((size, size))
    arr = np.asarray(image).astype(np.float32) / 255.0
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    arr = np.transpose(arr, (2, 0, 1))
    return torch.tensor(arr, dtype=torch.float32)


def collate_ocr(batch: list[OCRSample], tokenizer: ByteTokenizer, image_size: int, max_seq_len: Optional[int] = None) -> dict[str, torch.Tensor]:
    inputs = []
    labels = []
    images = []
    for sample in batch:
        prompt_ids = tokenizer.encode(sample.prompt)
        target_ids = tokenizer.encode(sample.target, add_eos=True)
        input_ids = prompt_ids + target_ids[:-1]
        label_ids = [-100] * max(len(prompt_ids) - 1, 0) + target_ids
        if max_seq_len is not None and len(input_ids) > max_seq_len:
            input_ids = input_ids[:max_seq_len]
            label_ids = label_ids[:max_seq_len]
        inputs.append(torch.tensor(input_ids, dtype=torch.long))
        labels.append(torch.tensor(label_ids, dtype=torch.long))
        images.append(pil_to_tensor(sample.image, size=image_size))

    max_len = max(x.size(0) for x in inputs)
    pad_id = tokenizer.pad_token_id
    input_batch = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    label_batch = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, (inp, lab) in enumerate(zip(inputs, labels)):
        input_batch[i, : inp.size(0)] = inp
        label_batch[i, : lab.size(0)] = lab

    return {
        "input_ids": input_batch,
        "labels": label_batch,
        "images": torch.stack(images, dim=0),
    }
