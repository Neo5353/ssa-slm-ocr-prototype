# Next steps

## What this project is

This is a **small multimodal OCR/document-reading prototype** built around a sparse self-attention decoder with image conditioning.

It is not a production OCR stack yet.

## What is already working

- end-to-end trainable local prototype
- synthetic OCR data generation
- optional real-image manifest training
- pretrained TrOCR vision backbone support
- explicit vision cross-attention support
- checkpointed experiments with improving validation loss

## Main bottlenecks

1. **real OCR quality** is still behind the loss curves
2. **dataset scale** is too small on the real side
3. **objective design** is still generic
4. **evaluation** is too loss-heavy and not OCR-specific enough

## Highest ROI improvements

1. build a real benchmark with CER/WER
2. train on CUDA with longer schedules
3. add crop/region supervision instead of only page-level prompting
4. unfreeze the pretrained vision encoder in a second training stage
5. expand the real corpus by 10-100x
6. compare against stronger document encoders and OCR-oriented decoders

## If turning this into a serious system

- move from a single generic prompt format toward structured OCR tasks
- add detection/cropping before transcription
- support layout-aware outputs for tables/forms
- separate transcription quality from downstream extraction quality
