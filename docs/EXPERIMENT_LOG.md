# Experiment log

## Checkpoint summary

| Run | Notes | Epochs | Best val loss |
| --- | --- | ---: | ---: |
| `ocr_slm` | early baseline | 4 | 2.3880 |
| `ocr_slm_v4_trocr_cpu` | pretrained TrOCR vision backbone, prefix-only fusion, CPU | 10 | 1.2144 |
| `ocr_slm_v5_trocr_cross_cpu` | adds explicit vision cross-attention | 10 | 1.2336 |
| `ocr_slm_v6_switch` | larger cross-attention variant with 64 vision output tokens | 6 | 1.2048 |

## What changed over time

1. **Baseline OCR prototype**
   - synthetic OCR/document samples
   - decoder-only SSA stack with lightweight image conditioning

2. **Pretrained vision upgrade**
   - switched to `microsoft/trocr-small-stage1` as the vision backbone
   - large improvement in validation loss versus the early baseline

3. **Cross-attention fusion**
   - added gated decoder cross-attention to vision tokens
   - improved architecture cleanliness, but did not clearly fix real OCR output quality by itself

4. **Latest v6 switch run**
   - larger decoder (`d_model=192`, `n_layers=6`, `n_heads=6`)
   - `pretrained_vision_output_tokens=64`
   - best current validation loss in this repo so far
   - qualitative real-image OCR still needs more verification

## Current read on the project

- Validation loss is improving.
- Real OCR quality is still the main bottleneck.
- The failure mode seen in earlier real-image runs was repetitive template-like output such as `SCAN SUMMARY / VLAN`.
- That points to **objective/data/task design** being the next big lever, not just more fusion layers.
