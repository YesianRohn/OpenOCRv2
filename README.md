<div align="center">

<h1> OpenOCRv2: General OCR for Scenes, Documents, and Multiple Languages </h1>

<h5 align="center"> If you find this project useful, please give us a star 🌟 </h5>

<a href="https://arxiv.org/abs/2612.19433"><img alt="arXiv 2612.19433" src="https://img.shields.io/badge/arXiv-2612.19433-b31b1b.svg?logo=arxiv"></a>
<a href="https://huggingface.co/spaces/hugging-apps/openocrv2"><img alt="Live Demo" src="https://img.shields.io/badge/Spaces-Try%20Demo-ff9d00?logo=huggingface"></a>
<a href="https://huggingface.co/Yesianrohn/OpenOCRv2"><img alt="Hugging Face models" src="https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?logo=huggingface"></a>
<a href="https://huggingface.co/datasets/Yesianrohn/OpenOCRv2-Eval"><img alt="Evaluation data" src="https://img.shields.io/badge/Hugging%20Face-Evaluation%20Data-FFD21E?logo=huggingface"></a>
<a href="https://huggingface.co/spaces/Yesianrohn/OpenOCRv2-Eval-Viewer"><img alt="Leaderboard and viewer" src="https://img.shields.io/badge/Spaces-Leaderboard-6c63ff?logo=huggingface"></a>
<a href="./LICENSE"><img alt="Apache License 2.0" src="https://img.shields.io/badge/License-Apache%202.0-blue.svg"></a>

English | [简体中文](./README_ch.md)

</div>

______________________________________________________________________

**OpenOCRv2** is a general OCR system developed by the [OpenOCR Team](https://github.com/Topdu/OpenOCR) at Fudan University. Both the AR and CTC recognizers support **229 languages across 10 scripts**. The system locates text in an image and returns a transcription, a polygon, and confidence scores for each text region. Both pipelines have fewer than 50M parameters.

This standalone repository provides the training code and configurations for the detector and both recognizers. You can run the [pretrained models](https://huggingface.co/Yesianrohn/OpenOCRv2) directly with Transformers. Training and inference work without a separate OpenOCR checkout.

<p align="center">
  <a href="https://arxiv.org/abs/2612.19433"><img src="./assets/overview.png" width="100%" alt="OpenOCRv2 data engine, shared detector, AR and CTC recognizers, and inference tasks"></a>
</p>

## 🚀 [Quick Start](./QUICKSTART.md)

⚡\[[Paper](https://arxiv.org/abs/2612.19433)\] \[[Live Demo](https://huggingface.co/spaces/hugging-apps/openocrv2)\] \[[Models](https://huggingface.co/Yesianrohn/OpenOCRv2)\] \[[Detection Training](./configs/det/openocrv2/)\] \[[Recognition Training](./configs/rec/openocrv2/)\] \[[Evaluation Data](https://huggingface.co/datasets/Yesianrohn/OpenOCRv2-Eval)\] \[[Leaderboard & Viewer](https://huggingface.co/spaces/Yesianrohn/OpenOCRv2-Eval-Viewer)\]

Choose [AR](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/main/rec_ar) for higher recognition accuracy or [CTC](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/main/rec_ctc) for lower latency. The [inference guide](./QUICKSTART.md) covers full-image OCR, text detection, and recognition of cropped text lines.

## Features

- **Multilingual OCR.** OpenOCRv2 supports Latin, Cyrillic, Chinese (Simplified and Traditional), Japanese, Korean, Arabic, Devanagari (Hindi), Bengali (Bangla), Thai, and Tibetan. You can read multiple languages in the same image without switching models or specifying a language.
- **Text detection.** OpenOCRv2-Det builds on [LRANet](https://arxiv.org/abs/2306.15142) and [Prism](https://arxiv.org/abs/2611.26254). It represents text contours with a small set of coefficients and learns from both dense and sparse supervision.
- **Text recognition.** The two recognizers extend [SVTRv2](https://arxiv.org/abs/2411.15858). They use the same visual encoder design and are trained independently. AR decodes one token at a time. CTC predicts character distributions in parallel.
- **Training data.** The data engine aligns predictions from three annotators. It retains valid regions for detection and uses crops with consensus transcriptions for recognition. From 12.32M unlabeled images, it produces 8.89M detection images and 67.26M recognition crops.

## Recent Updates

- **2026.12.15** 🔥 The [technical report](https://huggingface.co/papers/2612.19433), [evaluation data](https://huggingface.co/datasets/Yesianrohn/OpenOCRv2-Eval), and [interactive leaderboard](https://huggingface.co/spaces/Yesianrohn/OpenOCRv2-Eval-Viewer) are available on Hugging Face.
- **2026.12.11** Released the [detection](./configs/det/openocrv2/) and [recognition](./configs/rec/openocrv2/) training code and configurations.

## Models and Results

| Model | Parameters | Configuration | Pretrained weights |
| :--- | ---: | :--- | :--- |
| [OpenOCRv2-Det](./configs/det/openocrv2/) | 9.4M | [Training](./configs/det/openocrv2/openocrv2_det.json), [Architecture](./configs/det/openocrv2/openocrv2_det_arch.yml) | [det](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/main/det) |
| [OpenOCRv2-Rec-AR](./configs/rec/openocrv2/) | 36.7M | [AR](./configs/rec/openocrv2/openocrv2_rec_ar.yml) | [rec_ar](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/main/rec_ar) |
| [OpenOCRv2-Rec-CTC](./configs/rec/openocrv2/) | 22.0M | [CTC](./configs/rec/openocrv2/openocrv2_rec_ctc.yml) | [rec_ctc](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/main/rec_ctc) |

### Benchmark Results

The evaluation covers **35 tasks and 9,143 samples**. OpenOCRv2 AR ranks in the top three on 29 tasks among ten dedicated OCR systems. Scores below range from 0 to 100.

| Benchmark | Metric | AR | CTC | AR NSES | CTC NSES |
| :--- | :--- | ---: | ---: | ---: | ---: |
| ICDAR Series | Hmean | 56.07 | 55.51 | 93.22 | 92.86 |
| CC-OCR | Micro F1 | 78.11 | 76.75 | 90.94 | 90.09 |
| OCRBench v2 Subset | Mean sample score | 72.80 | 71.16 | 89.11 | 88.62 |

**Normalized Substring Edit Similarity (NSES)** measures how much of the labeled text the system recovers. It finds the closest substring in the OCR output for each reference, averages similarities within each image, then averages across eligible images. See the [evaluation protocol](https://huggingface.co/datasets/Yesianrohn/OpenOCRv2-Eval/blob/main/protocols/evaluation.md) for normalization and aggregation details.

| Pipeline | Total parameters | GPU latency (ms/image) |
| :--- | ---: | ---: |
| OpenOCRv2 AR | 46.02M | 452.88 |
| OpenOCRv2 CTC | 31.34M | 256.39 |

Latency includes detection and recognition on one NVIDIA RTX 3090. The report averages three timed passes over 340 images after warm-up. Component counts above are rounded independently.

Use the [viewer](https://huggingface.co/spaces/Yesianrohn/OpenOCRv2-Eval-Viewer) to compare predictions on the same image. To evaluate your own model, follow the [scoring guide](https://huggingface.co/datasets/Yesianrohn/OpenOCRv2-Eval/blob/main/evaluation/README.md) and load your JSONL file with **Open predictions**.

## Model Training

Clone this repository and follow the [training environment instructions](./QUICKSTART.md#training-environment). The configurations contain example data paths. Supply your own training and validation data.

- [Text detection](./configs/det/openocrv2/) covers Parquet annotations, backbone initialization, training, and checkpoint recovery.
- [Text recognition](./configs/rec/openocrv2/) covers LMDB crops, AR and CTC training, and validation.

## Citation

[OpenOCRv2 Technical Report: Towards the 2.0 Era of Open-Source General OCR Systems](https://arxiv.org/abs/2612.19433) · [Hugging Face Papers](https://huggingface.co/papers/2612.19433)

```bibtex
@misc{ye2026openocrv2technicalreport20,
  title={OpenOCRv2 Technical Report: Towards the 2.0 Era of Open-Source General OCR Systems},
  author={Xingsong Ye and Yongkun Du and Yuchen Su and Yanglin Huang and Zhixian Li and Cong Xu and Leyu Zhou and Conghan Yue and Zuxuan Wu and Yu-Gang Jiang and Zhineng Chen},
  year={2026},
  eprint={2612.19433},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.19433},
}
```

## License

The source code is released under the [Apache License 2.0](./LICENSE). Each benchmark retains its own [data terms](https://huggingface.co/datasets/Yesianrohn/OpenOCRv2-Eval#browse-the-core-images).
