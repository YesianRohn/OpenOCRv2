# OpenOCRv2 Weights

For inference, load the [released models](https://huggingface.co/Yesianrohn/OpenOCRv2) with Transformers. See the [Quick Start](../QUICKSTART.md) for full-image OCR, detection, and recognition.

| Component | Hugging Face subfolder |
| :--- | :--- |
| Text detector | [det](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/main/det) |
| Autoregressive recognizer | [rec_ar](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/main/rec_ar) |
| CTC recognizer | [rec_ctc](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/main/rec_ctc) |

## Detector training

The [detector training guide](../configs/det/openocrv2/) uses this directory for the initial HGNetV2-B4 backbone. From the repository root, run the following command once.

```bash
python tools/prepare_backbone.py \
    --backbone hgnetv2_b4 --deformable \
    --output weights/hgnetv2_b4_dcn_ssld_stage2.pt
```

The script loads `hgnetv2_b4.ssld_stage2_ft_in1k` from timm, removes the final stage and classification head, and adds two deformable residual adapters initialized as identity mappings. It refuses to overwrite an existing output file.

Pass the exported path to `--backbone-weights` for a new detection run. Use `--resume` with a training checkpoint to continue a previous run.
