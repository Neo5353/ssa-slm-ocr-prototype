# GPU scaling guide

This prototype runs on CPU and Apple MPS, but it will move much faster on CUDA.

## Immediate wins

1. **Train on NVIDIA CUDA, not CPU**
   - current CPU runs are stable but slow
   - use `--device cuda`

2. **Increase effective batch size**
   - raise `--batch-size`
   - or keep memory steady and raise `--accum-steps`

3. **Train longer**
   - the best runs here are still short: 6-10 epochs
   - with a GPU, 20-50 epoch experiments become cheap enough to iterate on

4. **Move to larger backbones carefully**
   - try larger TrOCR or Donut-style encoders
   - keep the SSA decoder small at first so you isolate the vision-side gain

## Recommended next GPU experiments

### A. Fastest high-value run

```bash
PYTHONPATH=src python train_ocr.py \
  --outdir artifacts/ocr_slm_cuda_v1 \
  --device cuda \
  --real-manifest data/real_ocr/manifest.jsonl \
  --pretrained-vision-backbone microsoft/trocr-small-stage1 \
  --freeze-pretrained-vision \
  --use-vision-cross-attention \
  --synthetic-style mixed \
  --prompt-style minimal \
  --batch-size 32 \
  --accum-steps 2 \
  --epochs 20
```

### B. Unfreeze the vision backbone after warmup

- first 3-5 epochs frozen
- then unfreeze and continue at a lower LR
- this is one of the highest-upside experiments in the repo

### C. Increase real-data weight

- today the real corpus is tiny
- on GPU, mix in much more real OCR data and harder augmentations
- if possible, overweight real examples relative to synthetic ones near the end of training

## Bigger changes that matter more than raw FLOPS

### 1. Better supervision

Right now the model is still doing generic next-token prediction over OCR-style prompts. Better options:

- tighter OCR transcription targets
- line-aware or region-aware targets
- masked loss focused on target text only
- curriculum from clean text → noisy crops → full documents

### 2. Better data

The current data recipe is useful, but not enough.

- more real scans
- forms, tables, receipts, invoices, diagrams, multilingual documents
- hard negatives: visually similar layouts with different text
- crop-level paired data instead of whole-page-only training

### 3. Better evaluation

Val loss is not enough. Add:

- CER / WER
- exact-match rate on short fields
- field extraction accuracy for forms
- qualitative benchmark set with frozen prompts

## Hardware suggestions

- **24 GB VRAM**: enough for serious iteration on this prototype
- **48+ GB VRAM**: comfortable for larger encoders, bigger batches, and partial unfreezing
- **Apple MPS**: usable for small tests, but this repo already hit MPS instability with pretrained-vision training

## Repo note

The public scripts now resolve `auto` device as:

1. CUDA
2. MPS
3. CPU

So on an NVIDIA box, the same commands will use the GPU automatically.
