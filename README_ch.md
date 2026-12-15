<div align="center">

<h1> OpenOCRv2：面向场景、文档与多语言的通用 OCR 系统 </h1>

<h5 align="center"> 如果本项目对您有帮助，欢迎点亮 Star 🌟 </h5>

<a href="https://arxiv.org/abs/2612.19433"><img alt="arXiv 2612.19433" src="https://img.shields.io/badge/arXiv-2612.19433-b31b1b.svg?logo=arxiv"></a>
<a href="https://huggingface.co/spaces/hugging-apps/openocrv2"><img alt="在线体验" src="https://img.shields.io/badge/Spaces-Try%20Demo-ff9d00?logo=huggingface"></a>
<a href="https://huggingface.co/Yesianrohn/OpenOCRv2"><img alt="Hugging Face models" src="https://img.shields.io/badge/Hugging%20Face-Models-FFD21E?logo=huggingface"></a>
<a href="https://huggingface.co/datasets/Yesianrohn/OpenOCRv2-Eval"><img alt="Evaluation data" src="https://img.shields.io/badge/Hugging%20Face-Evaluation%20Data-FFD21E?logo=huggingface"></a>
<a href="https://huggingface.co/spaces/Yesianrohn/OpenOCRv2-Eval-Viewer"><img alt="Leaderboard and viewer" src="https://img.shields.io/badge/Spaces-Leaderboard-6c63ff?logo=huggingface"></a>
<a href="./LICENSE"><img alt="Apache License 2.0" src="https://img.shields.io/badge/License-Apache%202.0-blue.svg"></a>

简体中文 | [English](./README.md)

</div>

______________________________________________________________________

**OpenOCRv2** 是复旦大学 [OpenOCR Team](https://github.com/Topdu/OpenOCR) 开发的通用 OCR 系统。AR 和 CTC 两个识别器均支持 **229 种语言，涵盖 10 种书写系统**，推理时无需指定语种。系统能定位图像中的文字，返回每个文本区域的识别结果、多边形坐标和置信度。每套方案的检测器和识别器加起来都不到 5,000 万个参数。

本仓库独立提供检测器和两种识别器的训练代码及配置。使用 Transformers 即可直接加载[预训练模型](https://huggingface.co/Yesianrohn/OpenOCRv2)。训练和推理均无需另行克隆 OpenOCR 仓库。

<p align="center">
  <a href="https://arxiv.org/abs/2612.19433"><img src="./assets/overview.png" width="100%" alt="OpenOCRv2 数据引擎、共享检测器、AR 与 CTC 识别器和推理任务"></a>
</p>

## 🚀 [快速开始](./QUICKSTART.md)

⚡\[[技术报告](https://arxiv.org/abs/2612.19433)\] \[[在线体验](https://huggingface.co/spaces/hugging-apps/openocrv2)\] \[[模型下载](https://huggingface.co/Yesianrohn/OpenOCRv2)\] \[[检测训练](./configs/det/openocrv2/)\] \[[识别训练](./configs/rec/openocrv2/)\] \[[评测数据](https://huggingface.co/datasets/Yesianrohn/OpenOCRv2-Eval)\] \[[排行榜与可视化](https://huggingface.co/spaces/Yesianrohn/OpenOCRv2-Eval-Viewer)\]

优先考虑识别精度时可选择 [AR](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/main/rec_ar)，需要更低的推理延迟时可选择 [CTC](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/main/rec_ctc)。[推理指南](./QUICKSTART.md)提供整图 OCR、单独文本检测和裁剪图识别的示例。

## 核心特性

- **多语言识别**　支持拉丁字母、西里尔字母、中文（简体和繁体）、日文、韩文、阿拉伯字母、天城文（印地语等）、孟加拉文、泰文和藏文。同一张图中即使包含多种语言，也无需切换模型。
- **文本检测**　OpenOCRv2-Det 在 [LRANet](https://arxiv.org/abs/2306.15142) 和 [Prism](https://arxiv.org/abs/2611.26254) 的基础上改进，用少量系数表示文本轮廓，结合稠密监督和稀疏监督进行训练。
- **文本识别**　两个识别器均基于 [SVTRv2](https://arxiv.org/abs/2411.15858) 改进，采用相同的视觉编码器架构，独立训练。AR 逐个生成词元，CTC 并行预测各位置的字符分布。
- **训练数据**　数据引擎对齐三个标注器的预测，保留有效文本区域用于检测训练，选取转写达成共识的裁剪图用于识别训练。共从 1,232 万张无标注图像中得到 889 万张检测图像和 6,726 万张识别裁剪图。

## 近期更新

- **2026.12.15** 🔥 [技术报告](https://huggingface.co/papers/2612.19433)、[评测数据](https://huggingface.co/datasets/Yesianrohn/OpenOCRv2-Eval)和[交互式排行榜](https://huggingface.co/spaces/Yesianrohn/OpenOCRv2-Eval-Viewer)已上线 Hugging Face。
- **2026.12.11** 发布[文本检测](./configs/det/openocrv2/)与[文本识别](./configs/rec/openocrv2/)的训练代码和配置。

## 模型与结果

| 模型 | 参数量 | 训练配置 | 预训练权重 |
| :--- | ---: | :--- | :--- |
| [OpenOCRv2-Det](./configs/det/openocrv2/) | 9.4M | [训练](./configs/det/openocrv2/openocrv2_det.json), [架构](./configs/det/openocrv2/openocrv2_det_arch.yml) | [det](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/main/det) |
| [OpenOCRv2-Rec-AR](./configs/rec/openocrv2/) | 36.7M | [AR](./configs/rec/openocrv2/openocrv2_rec_ar.yml) | [rec_ar](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/main/rec_ar) |
| [OpenOCRv2-Rec-CTC](./configs/rec/openocrv2/) | 22.0M | [CTC](./configs/rec/openocrv2/openocrv2_rec_ctc.yml) | [rec_ctc](https://huggingface.co/Yesianrohn/OpenOCRv2/tree/main/rec_ctc) |

### 基准测试

评测覆盖 **35 项任务、9,143 个样本**。在十套专用 OCR 系统中，OpenOCRv2 AR 在 29 项任务上位列前三。下表各项得分范围均为 0 到 100。

| 评测基准 | 指标 | AR | CTC | AR NSES | CTC NSES |
| :--- | :--- | ---: | ---: | ---: | ---: |
| ICDAR Series | Hmean | 56.07 | 55.51 | 93.22 | 92.86 |
| CC-OCR | Micro F1 | 78.11 | 76.75 | 90.94 | 90.09 |
| OCRBench v2 Subset | 样本平均分 | 72.80 | 71.16 | 89.11 | 88.62 |

**归一化子串编辑相似度（Normalized Substring Edit Similarity，NSES）** 衡量模型识别出了多少已标注的文字。对每条标注，在 OCR 输出中寻找最匹配的子串，先在每张图内对相似度取平均，再对所有符合条件的图像取平均。归一化和汇总方法见[评测协议](https://huggingface.co/datasets/Yesianrohn/OpenOCRv2-Eval/blob/main/protocols/evaluation.md)。

| 方案 | 总参数量 | GPU 延迟（毫秒/张） |
| :--- | ---: | ---: |
| OpenOCRv2 AR | 46.02M | 452.88 |
| OpenOCRv2 CTC | 31.34M | 256.39 |

延迟包含检测与识别的完整过程。使用单张 NVIDIA RTX 3090，预热后对 340 张图像计时三轮，报告每张图像的平均耗时。模型表中的各组件参数量分别四舍五入至小数点后一位。

在[交互式排行榜](https://huggingface.co/spaces/Yesianrohn/OpenOCRv2-Eval-Viewer)中可以逐图对比模型预测。评测自己的模型时，可按[评分指南](https://huggingface.co/datasets/Yesianrohn/OpenOCRv2-Eval/blob/main/evaluation/README.md)生成预测文件，再通过 **Open predictions** 加载本地 JSONL 文件。

## 模型训练

克隆本仓库后，按照[训练环境说明](./QUICKSTART.md#training-environment)安装依赖。配置中的数据路径为示例，请根据自己的训练集和验证集修改。

- [文本检测](./configs/det/openocrv2/)介绍 Parquet 标注格式、主干网络初始化、训练和断点恢复。
- [文本识别](./configs/rec/openocrv2/)介绍 LMDB 裁剪图格式、AR 与 CTC 的训练及验证。

## 引用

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

## 许可证

本仓库代码采用 [Apache License 2.0](./LICENSE)。各评测数据集的使用条款见[数据来源说明](https://huggingface.co/datasets/Yesianrohn/OpenOCRv2-Eval#browse-the-core-images)。
