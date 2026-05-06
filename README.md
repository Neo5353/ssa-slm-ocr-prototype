# SSA SLM Prototype

Public export of the current sparse self-attention multimodal OCR prototype.

## What this is

This repo is a **small language model + vision-conditioning OCR experiment**.

Core idea:

- a decoder-only sparse self-attention language model
- conditioned on image tokens
- trained on synthetic OCR-style data plus a small real-image manifest
- extended with optional pretrained TrOCR vision features and optional decoder cross-attention

This is a research prototype, not a production OCR engine.

## Current status

- local training pipeline works
- smoke tests pass
- pretrained vision backbone support works
- explicit vision cross-attention support works
- best validation loss in this repo so far: **1.2048** (`artifacts/ocr_slm_v6_switch`)
- biggest open problem: **real OCR output quality still lags the loss curves**

Earlier real-image testing showed collapse into repetitive template-like output such as `SCAN SUMMARY / VLAN`, which is why the next work should focus more on data, supervision, and evaluation than on architecture tweaks alone.

## Repo layout

- `src/ssa_slm/` — model, config, tokenizer, multimodal adapters, sparse mask logic
- `train_ocr.py` — training entrypoint
- `eval_ocr.py` — quick synthetic eval
- `run_ocr_image.py` — run a trained checkpoint on a real image
- `prepare_real_ocr_data.py` — helper for manifest-backed real OCR data
- `SSA_SLM_MAX_CONTEXT_SPEC.md` — architecture/product spec
- `data/real_ocr/` — small real-image OCR sample set + manifest
- `artifacts/` — saved checkpoints and histories
- `docs/EXPERIMENT_LOG.md` — experiment summary
- `docs/GPU_SCALING.md` — how to push this forward with NVIDIA GPUs
- `docs/NEXT_STEPS.md` — practical roadmap

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

PYTHONPATH=src python -m pytest tests/test_smoke.py
PYTHONPATH=src python train_ocr.py --outdir artifacts/ocr_slm
PYTHONPATH=src python eval_ocr.py --checkpoint artifacts/ocr_slm/best.pt --samples 5
PYTHONPATH=src python run_ocr_image.py --checkpoint artifacts/ocr_slm/best.pt --image path/to/image.png
```

## Recommended training recipe in this repo

```bash
PYTHONPATH=src python train_ocr.py \
  --outdir artifacts/ocr_slm_v6_like \
  --real-manifest data/real_ocr/manifest.jsonl \
  --pretrained-vision-backbone microsoft/trocr-small-stage1 \
  --freeze-pretrained-vision \
  --use-vision-cross-attention \
  --pretrained-vision-output-tokens 64 \
  --d-model 192 \
  --n-layers 6 \
  --n-heads 6 \
  --d-ff 768 \
  --synthetic-style mixed \
  --prompt-style minimal \
  --epochs 10
```

## GPU notes

- public scripts now resolve `--device auto` as **CUDA → MPS → CPU**
- if you have NVIDIA, just run with `--device auto` or `--device cuda`
- for serious iteration, read `docs/GPU_SCALING.md`

## Checkpoints

The `artifacts/` folder contains the saved runs from this workspace.

Important note:

- GitHub rejects files above 100 MB
- `artifacts/ocr_slm_v6_switch/best.pt` is therefore stored in split chunks in this public repo
- rebuild it with:

```bash
bash scripts/reassemble_checkpoint.sh
```

## Best current read

This project already proved a few useful things:

1. pretrained vision features help a lot
2. cross-attention is easy to wire in, but not a silver bullet
3. training stability is fine on CPU and should improve materially on CUDA
4. the next major gains will likely come from **better OCR-specific supervision + much more real data**

## Documentation to read next

- `docs/EXPERIMENT_LOG.md`
- `docs/GPU_SCALING.md`
- `docs/NEXT_STEPS.md`
