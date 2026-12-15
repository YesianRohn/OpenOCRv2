# OpenOCRv2-Rec

\[[Paper](https://arxiv.org/abs/2612.19433)\] \[[Pretrained models](https://huggingface.co/Yesianrohn/OpenOCRv2)\] \[[Inference](../../../QUICKSTART.md#4-text-recognition)\] \[[Detection training](../../det/openocrv2/)\]

## 1. Introduction

Both the AR and CTC recognizers support **229 languages across 10 scripts**. The two models build on [SVTRv2](https://arxiv.org/abs/2411.15858). The [visual encoder](../../../openrec/modeling/encoders/svtrv2_modern.py) uses local convolutional blocks followed by global attention. The AR decoder reads two-dimensional features one token at a time. The CTC variant pools features along the height and predicts all positions in parallel. The two models are trained independently.

| Model | Decoder | Parameters | Training configuration | Weights |
| :--- | :--- | ---: | :--- | :--- |
| OpenOCRv2-Rec-AR | [Autoregressive](../../../openrec/modeling/decoders/modern_ar_decoder.py) | 36.7M | [AR](./openocrv2_rec_ar.yml) | [rec_ar](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/main/rec_ar) |
| OpenOCRv2-Rec-CTC | [CTC](../../../openrec/modeling/decoders/ctc_decoder.py) | 22.0M | [CTC](./openocrv2_rec_ctc.yml) | [rec_ctc](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/main/rec_ctc) |

## 2. Dataset Preparation

Follow the [training environment guide](../../../QUICKSTART.md#training-environment). Edit the selected YAML to point `Train.dataset.data_dir_list` and `Eval.dataset.data_dir_list` to your training and validation LMDB directories. Each entry points directly to one database. The sample paths for Chinese, English, and multilingual crops are placeholders.

The [data loader](../../../tools/data/ratio_dataset_tvresize.py) reads the following keys. Sample indices start at 1 and use nine digits.

| Key | Value |
| :--- | :--- |
| `num-samples` | Number of samples as a decimal string |
| `image-000000001` | Encoded text crop |
| `label-000000001` | UTF-8 transcription |
| `wh-000000001` | Optional width and height, for example `128_32`. The loader reads the image dimensions if this key is absent. |

Both configurations use the [multilingual character dictionary](../../../tools/utils/mlt_dict.txt). Keep the character order consistent when loading a trained checkpoint.

## 3. Model Training

Run the command for your chosen decoder from the repository root. The examples use eight GPUs. Keep the number of visible GPUs equal to the number of processes. For a single GPU, use `CUDA_VISIBLE_DEVICES=0` and `--nproc-per-node=1` on Linux.

### AR

```bash
torchrun --standalone --nproc-per-node=8 tools/train_rec.py \
    -c configs/rec/openocrv2/openocrv2_rec_ar.yml
```

### CTC

```bash
torchrun --standalone --nproc-per-node=8 tools/train_rec.py \
    -c configs/rec/openocrv2/openocrv2_rec_ctc.yml
```

The [training entry point](../../../tools/train_rec.py) evaluates on the configured validation set during training. Set `Global.output_dir` to change the checkpoint directory. Adjust `Train.sampler.first_bs` to fit your GPU memory. For a short test run, keep `Global.epoch_num` greater than `LRScheduler.warmup_epoch` so OneCycleLR can decay the learning rate after warm-up.

| Model | Default output directory |
| :--- | :--- |
| AR | `output/rec/openocrv2_svtrv2_ar_neo/` |
| CTC | `output/rec/openocrv2_svtrv2_neo_ctc/` |

### Resume training

The `latest.pth` checkpoint includes optimizer and scheduler state. To resume the AR run, use the same configuration and add the checkpoint path.

```bash
torchrun --standalone --nproc-per-node=8 tools/train_rec.py \
    -c configs/rec/openocrv2/openocrv2_rec_ar.yml \
    -o Global.checkpoints=output/rec/openocrv2_svtrv2_ar_neo/latest.pth
```

To initialize a new training run from the model weights alone, use `Global.pretrained_model` instead of `Global.checkpoints`.

## 4. Evaluation

To evaluate a saved recognition checkpoint on your own LMDB validation data, set `Eval.dataset.data_dir_list` in the corresponding YAML and run the following from the repository root. This example uses the AR configuration and its best checkpoint.

```python
from pathlib import Path
from tools.engine.config import Config
from tools.engine.trainer import Trainer

cfg = Config("configs/rec/openocrv2/openocrv2_rec_ar.yml")
checkpoint = Path(cfg.cfg["Global"]["output_dir"]) / "best.pth"
if not checkpoint.is_file():
    raise FileNotFoundError(checkpoint)
cfg.cfg["Global"].update(checkpoints=None, pretrained_model=str(checkpoint))
trainer = Trainer(cfg, mode="eval", task="rec")
print(trainer.eval())
```

For full-image OCR and comparisons on the three public benchmarks, see [Benchmark Evaluation](../../../QUICKSTART.md#5-benchmark-evaluation).
