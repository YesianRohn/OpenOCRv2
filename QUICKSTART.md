# OpenOCRv2 Quick Start

\[[English](./README.md)\] \[[简体中文](./README_ch.md)\] \[[Models](https://huggingface.co/Yesianrohn/OpenOCRv2)\] \[[Leaderboard](https://huggingface.co/spaces/Yesianrohn/OpenOCRv2-Eval-Viewer)\]

[Try OpenOCRv2 on Hugging Face Spaces](https://huggingface.co/spaces/hugging-apps/openocrv2). Upload an image or select an example, choose AR or CTC, and click **Run OCR** to see the detected regions and recognized text. Thanks to Poli from Hugging Face for building the demo.

## 1. Installation

For inference, use a fresh Python 3.11 environment. The following versions were tested on CPU. For CUDA, install the matching [PyTorch build](https://pytorch.org/get-started/locally/) first and skip the first command.

```bash
python -m pip install torch==2.14.0
python -m pip install transformers==5.22.2 safetensors==0.8.0 numpy==2.2.6 pillow==12.3.0 opencv-python-headless==5.0.0.93
```

The examples load model code and weights from [Yesianrohn/OpenOCRv2](https://huggingface.co/Yesianrohn/OpenOCRv2) with `trust_remote_code=True`. The first run downloads the subfolders you select. To train from source, see [Training environment](#training-environment).

## 2. Text Detection + Recognition (OCR)

Both the AR and CTC recognizers support **229 languages across 10 scripts**. You can use either recognizer without specifying the input language.

Replace `page.jpg` with a scene photograph or document. The detector takes an RGB image. The OCR pipeline crops the text regions and passes them to the recognizer.

```python
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel

repo = "Yesianrohn/OpenOCRv2"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(subfolder):
    model = AutoModel.from_pretrained(repo, subfolder=subfolder, trust_remote_code=True)
    return model.to(device).eval()


with Image.open("page.jpg") as source:
    image = np.asarray(source.convert("RGB"))

det = load_model("det")
rec = load_model("rec_ar")  # Use "rec_ctc" for lower latency.
result = det.ocr(image, rec)

print("\n".join(result["text"]))
for region in result["regions"]:
    print(region["text"], region["rec_score"], region["quad"].tolist())
```

`result["text"]` and `result["regions"]` follow the same reading order. Each region includes the transcription, detection score (`det_score`), recognition score (`rec_score`), quadrilateral (`quad`), and contour (`polygon`). Use `region["polygon"].reshape(-1, 2)` to get the contour as pixel coordinates.

### Optional settings

The following examples reuse the models and image above.

```python
result = det.ocr(image, rec, reading_order="layout", deduplicate=True)
```

| Option | Default | Usage |
| :--- | :--- | :--- |
| `reading_order` | `"top_left"` | The default sorts by the top left corner. Use `"layout"` to group lines and read separated columns from left to right. |
| `deduplicate` | `False` | Suppress a smaller region when a larger region with text covers more than 80% of it. The threshold drops to 60% if the larger transcription contains the smaller one. |
| `drop_score` | `0.0` | Filter regions by recognition confidence. |
| `batch_size` | `32` | Number of text crops in each recognition batch. |

## 3. Text Detection

For detection alone, load only `det` with the helper above. Pass a list of RGB images.

```python
page = det.detect([image])[0]
for polygon, score in zip(page["polygons"], page["scores"]):
    print(float(score), polygon.reshape(-1, 2).tolist())
```

## 4. Text Recognition

If your text lines are already cropped, load only `rec_ar` or `rec_ctc`. The standalone recognition API expects upright **BGR** crops. OpenCV reads them in this order by default.

```python
import cv2

crop = cv2.imread("line.jpg", cv2.IMREAD_COLOR)
if crop is None:
    raise FileNotFoundError("line.jpg")
for text, confidence in rec.recognize([crop]):
    print(text, confidence)
```

If your crop comes from an RGB NumPy array, use `rgb_crop[..., ::-1].copy()` before calling `rec.recognize`. The full OCR pipeline handles this conversion internally.

## 5. Benchmark Evaluation

The [OpenOCRv2-Eval repository](https://huggingface.co/datasets/Yesianrohn/OpenOCRv2-Eval) provides the scoring scripts. To download only the evaluator and protocols, run the following in a separate environment.

```bash
python -m pip install -U huggingface_hub
hf download Yesianrohn/OpenOCRv2-Eval --repo-type dataset --include "evaluation/*" --include "protocols/*" --local-dir OpenOCRv2-Eval
cd OpenOCRv2-Eval
```

Follow the [evaluation guide](https://huggingface.co/datasets/Yesianrohn/OpenOCRv2-Eval/blob/main/evaluation/README.md) to install the scoring dependencies, prepare the benchmark inputs, and export one JSONL prediction per sample. Each task has its own [output format](https://huggingface.co/datasets/Yesianrohn/OpenOCRv2-Eval/blob/main/evaluation/example_predictions.jsonl).

Run the scorer from the `OpenOCRv2-Eval` directory.

```bash
python evaluation/evaluate.py --data-root benchmarks --predictions predictions.jsonl --output scores.json
```

For a partial run, add `--allow-partial`. To inspect individual samples, select **Open predictions** in the [viewer](https://huggingface.co/spaces/Yesianrohn/OpenOCRv2-Eval-Viewer).

## Training environment

Use a separate Python 3.11 environment for training. The recognition augmentation pipeline uses `imgaug` and NumPy 1.x. Install compatible builds of [PyTorch and torchvision](https://pytorch.org/get-started/locally/) for your device, then run the following commands.

```bash
git clone https://github.com/YesianRohn/OpenOCRv2.git
cd OpenOCRv2
python -m pip install -r requirements.txt
```

Run training commands from the repository root so the relative paths to the contour basis and character dictionary resolve correctly. The example configurations contain placeholder paths for external data.

- [OpenOCRv2-Det](./configs/det/openocrv2/) uses full images and polygons stored in Parquet shards.
- [OpenOCRv2-Rec](./configs/rec/openocrv2/) uses cropped text images and transcriptions stored in LMDB databases.
