from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from PIL import Image


def ocr_image(path: Path) -> str:
    return subprocess.run(["tesseract", str(path), "stdout"], capture_output=True, text=True).stdout.strip()


def pdf_page_text(pdf: Path, page: int) -> str:
    return subprocess.run(
        ["pdftotext", "-f", str(page), "-l", str(page), str(pdf), "-"],
        capture_output=True,
        text=True,
    ).stdout.strip()


def render_pdf_page(pdf: Path, page: int, out_prefix: Path) -> Path:
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["pdftoppm", "-f", str(page), "-l", str(page), "-png", str(pdf), str(out_prefix)],
        check=True,
        capture_output=True,
        text=True,
    )
    matches = sorted(out_prefix.parent.glob(f"{out_prefix.name}-*.png"))
    if not matches:
        raise FileNotFoundError(f"no rendered page found for {pdf}")
    return matches[0]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", type=str, default="data/real_ocr")
    args = p.parse_args()

    workspace = Path("/Users/neo/Documents/neo-workspace")
    outdir = Path(args.outdir)
    images_dir = outdir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = outdir / "manifest.jsonl"

    image_assets = [
        workspace / "docmaster/tests/documents/simulated_handwriting.png",
        workspace / "docmaster/tests/documents/synthetic_invoice.png",
        workspace / "monkeyocr/asserts/Example_for_financial_report_01.png",
        workspace / "monkeyocr/asserts/Example_for_financial_report_02.png",
        workspace / "monkeyocr/asserts/Example_for_formula_document.jpg",
        workspace / "monkeyocr/asserts/Example_for_newspaper.png",
        workspace / "monkeyocr/asserts/Example_for_table_document.png",
    ]
    pdf_assets = [
        workspace / "docmaster/tests/documents/got_ocr_paper.pdf",
        workspace / "docmaster/tests/documents/irs_1040_form.pdf",
        workspace / "docmaster/tests/documents/multilingual_paper.pdf",
        workspace / "docmaster/tests/documents/sample_general.pdf",
        workspace / "docmaster/tests/documents/simple_sample.pdf",
    ]

    rows = []
    for src in image_assets:
        if not src.exists():
            continue
        dst = images_dir / src.name
        Image.open(src).convert("RGB").save(dst)
        text = ocr_image(dst)
        if text:
            rows.append({"image": str(dst), "target": text[:1200], "prompt": "ocr document:\n"})

    for pdf in pdf_assets:
        if not pdf.exists():
            continue
        img_path = render_pdf_page(pdf, 1, images_dir / pdf.stem)
        text = pdf_page_text(pdf, 1)
        if text:
            rows.append({"image": str(img_path), "target": text[:1500], "prompt": "ocr document:\n"})

    with open(manifest_path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    print(f"wrote {len(rows)} rows to {manifest_path}")


if __name__ == "__main__":
    main()
