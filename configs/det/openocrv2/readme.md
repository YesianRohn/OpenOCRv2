# OpenOCRv2-Det

\[[Paper](https://arxiv.org/abs/2612.19433)\] \[[Pretrained detector](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/main/det)\] \[[Inference](../../../QUICKSTART.md#3-text-detection)\] \[[Recognition training](../../rec/openocrv2/)\]

## 1. Introduction

OpenOCRv2-Det uses a truncated HGNetV2-B4 backbone with deformable adapters at strides 8 and 16. A projection layer and a low-rank contour head predict text regions using 14 coefficients per contour. Both recognition pipelines share this 9.4M-parameter detector.

| Configuration | Purpose |
| :--- | :--- |
| [openocrv2_det.json](./openocrv2_det.json) | Training with [train_openocrv2_det.py](../../../tools/train_openocrv2_det.py) |
| [openocrv2_det_arch.yml](./openocrv2_det_arch.yml) | Constructing the model, loss, and postprocessor through the OpenOCR registries |

## 2. Dataset Preparation

Follow the [training environment guide](../../../QUICKSTART.md#training-environment). In the JSON configuration, set `train.parquet_files` to the paths or glob patterns for your shards. Relative paths are resolved from your working directory. Each row represents one image.

| Column | Format |
| :--- | :--- |
| `image` | Encoded image bytes, or a struct with a `bytes` field |
| `label` | A JSON string containing a list of text polygons in original image coordinates |

The decoded `label` value for one text region looks like this.

```json
[{"points": [[12, 20], [184, 17], [187, 48], [15, 52]]}]
```

Provide at least four vertices per polygon in contour order. The [Parquet loader](../../../tools/data/parquet_text_dataset.py) reads geometry from `points` and derives the image size from the decoded bytes. The [contour basis](../../../assets/lra_totaltext_14.npz) is included in the repository.

## 3. Model Training

Run all commands from the repository root. Prepare the [initial backbone weights](../../../weights/) once with [prepare_backbone.py](../../../tools/prepare_backbone.py).

```bash
python tools/prepare_backbone.py \
    --backbone hgnetv2_b4 --deformable \
    --output weights/hgnetv2_b4_dcn_ssld_stage2.pt
```

The script downloads the timm classification checkpoint, keeps the first three stages, and initializes the deformable adapters. To use an offline checkpoint, add `--checkpoint /path/to/classification.safetensors`. Existing output files are protected against overwriting.

Start training with one process per GPU. The following example uses eight GPUs.

```bash
torchrun --standalone --nproc-per-node=8 tools/train_openocrv2_det.py \
    --config configs/det/openocrv2/openocrv2_det.json \
    --backbone-weights weights/hgnetv2_b4_dcn_ssld_stage2.pt
```

Omit `--backbone-weights` to train from random initialization. The training loop supports exponential moving averages and step-based checkpointing. It saves checkpoints under `runs/openocrv2_det/` by default. To pause after a short trial, add `--max-steps 10`.

### Resume training

```bash
torchrun --standalone --nproc-per-node=8 tools/train_openocrv2_det.py \
    --config configs/det/openocrv2/openocrv2_det.json \
    --resume runs/openocrv2_det/last.pt
```

Use `--resume` on its own without `--backbone-weights` or `--weights`. The detection loop does not run automatic validation. For the report benchmarks, see [Benchmark Evaluation](../../../QUICKSTART.md#5-benchmark-evaluation).

## 4. Model Components

| Component | Implementation |
| :--- | :--- |
| Backbone | [HGNetV2](../../../opendet/modeling/backbones/hgnetv2.py) with [DCNv2](../../../opendet/modeling/backbones/dcnv2.py) |
| Neck | [LRAProjection](../../../opendet/modeling/necks/lra_projection.py) |
| Head | [LRAHead](../../../opendet/modeling/heads/lra_head.py) |
| Loss | [LRALoss](../../../opendet/losses/lra_loss.py) |
| Postprocessing | [LRAPostProcess](../../../opendet/postprocess/lra_postprocess.py) |

The architecture YAML lets you build these components independently.

```python
import yaml
from opendet.modeling import build_model
from opendet.losses import build_loss
from opendet.postprocess import build_post_process

with open("configs/det/openocrv2/openocrv2_det_arch.yml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
model = build_model(cfg["Architecture"])
criterion = build_loss(cfg["Loss"])
postprocess = build_post_process(cfg["PostProcess"], {})
```
