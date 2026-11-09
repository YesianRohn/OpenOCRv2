# OpenOCRv2

OpenOCRv2 最终版本训练代码。仓库以原始 OpenOCR 为底，保留其包结构与注册表，
新增的两个模型都按上游约定接入，可以直接与上游仓库合并。

- **OpenOCRv2-Rec**：识别模型，位于 `openrec/`，入口 `tools/train_rec.py`
- **OpenOCRv2-Det**：检测模型，位于 `opendet/`，训练入口 `tools/train_openocrv2_det.py`

数据制作脚本、评测与推理脚本、上游 OpenOCR 中与本次训练无关的模型族
（CMER、UniRec、ScriptMoE 等）未收录。上游的 DBNet 检测支线与共享 Trainer
入口保持原样。

## 目录结构

```
OpenOCRv2/
├── configs/
│   ├── rec/openocrv2/
│   │   ├── openocrv2_rec_ar.yml          # AR 解码器版本
│   │   └── openocrv2_rec_ctc.yml         # CTC 解码器版本
│   └── det/openocrv2/
│       ├── openocrv2_det.json      # 训练配置
│       └── openocrv2_det_arch.yml  # 注册表架构配置
├── openrec/                            # 识别模型、损失、指标、前后处理
├── opendet/
│   ├── modeling/
│   │   ├── backbones/hgnetv2.py        # HGNetv2 与 DCNv2 残差瓶颈
│   │   ├── backbones/dcnv2.py          # 可变形卷积
│   │   ├── necks/lra_projection.py     # 单尺度特征投影
│   │   └── heads/lra_head.py           # 稠密 / 稀疏轮廓系数预测
│   ├── losses/lra_loss.py              # OHEM 分类与匈牙利匹配回归
│   ├── postprocess/lra_postprocess.py  # 系数重建、打分与 NMS
│   └── ...                             # 上游 DBNet 与 RepViT 文件
├── tools/
│   ├── train_rec.py                    # 识别训练入口
│   ├── train_openocrv2_det.py          # 检测专用训练循环
│   ├── train_det.py                    # 上游共享 Trainer 入口
│   ├── prepare_backbone.py             # HGNetv2 预训练权重导出
│   ├── data/                           # 识别数据集 + 检测数据集与增强
│   └── utils/                          # 字符字典、basis、检查点、训练状态
├── assets/lra_totaltext_14.npz         # LRA 轮廓基函数（14 阶）
├── requirements.txt
├── MANIFEST.md                         # 文件清单与来源哈希
├── MERGE.md                            # 合并回上游的补丁清单
├── LICENSE                             # Apache-2.0（OpenOCR）
└── THIRD_PARTY_LICENSE.txt             # Apache-2.0（第三方代码）
```

`weights/` 与 `runs/` 不入库，前者放预训练权重，后者是训练输出。

## 环境

```bash
pip install -r requirements.txt
```

识别与检测共用一套依赖，版本差异见 `requirements.txt` 注释。检测侧固定
`timm==1.0.30`，因为 HGNetv2 的模块命名与该版本绑定。

## 数据

两个模型都从外部目录读取数据，仓库内不含数据。

仓库只提供通用的目录模板，不包含任何具体数据。默认路径以仓库根目录为工作
目录，指向 `../../data/`，可以按实际部署修改。

**识别**：每个 `data_dir_list` 条目是一个 LMDB 数据集目录。

```
data/
├── rec/
│   ├── ch/            # 中文训练集
│   ├── en/            # 英文训练集
│   └── mlt/           # 多语种训练集
└── eval/
    └── web/           # 验证集
```

配置里只保留三语主干，公开或自有补充集按需追加到 `data_dir_list`。

字符字典在 `tools/utils/mlt_dict.txt`，配置按 `./tools/utils/mlt_dict.txt`
引用，需要从仓库根目录启动训练。

**检测**：配置读取 parquet 分片。

```
data/det/train-*.parquet
```

换机器时改 `train.parquet_files`。单条记录包含 `image`（图像字节）、`label`
（纯检测 JSON，每项一个 `points` 多边形）、`width`、`height`、`source`。

## 训练

### 识别：AR 版本

```bash
cd OpenOCRv2
torchrun --nproc_per_node=8 tools/train_rec.py \
    --c configs/rec/openocrv2/openocrv2_rec_ar.yml
```

### 识别：CTC 版本

```bash
torchrun --nproc_per_node=8 tools/train_rec.py \
    --c configs/rec/openocrv2/openocrv2_rec_ctc.yml
```

两版共享同一个编码器，只有解码器不同。

### 检测：准备主干权重

训练不会自动下载预训练权重。只传配置而不传 `--backbone-weights` 就是随机
初始化。

```bash
python tools/prepare_backbone.py \
    --backbone hgnetv2_b4 --deformable \
    --output weights/hgnetv2_b4_dcn_ssld_stage2.pt
```

### 检测：训练

```bash
torchrun --standalone --nproc-per-node=8 tools/train_openocrv2_det.py \
    --config configs/det/openocrv2/openocrv2_det.json \
    --backbone-weights weights/hgnetv2_b4_dcn_ssld_stage2.pt
```

恢复训练时去掉 `--backbone-weights`，改用 `--resume runs/<run>/last.pt`。
两者不能同时传入，脚本会直接报错。

## 与 OpenOCR 的兼容方式

检测模型不再是一个自包含的类，而是拆成 `opendet` 注册表中的三个组件，由
`opendet.modeling.build_model` 组装成上游的 `BaseDetector`。

| 组件 | 注册名 | 文件 |
|---|---|---|
| 主干 | `HGNetV2` | `opendet/modeling/backbones/hgnetv2.py` |
| 颈部 | `LRAProjection` | `opendet/modeling/necks/lra_projection.py` |
| 头部 | `LRAHead` | `opendet/modeling/heads/lra_head.py` |
| 损失 | `LRALoss` | `opendet/losses/lra_loss.py` |
| 后处理 | `LRAPostProcess` | `opendet/postprocess/lra_postprocess.py` |

按上游方式构建模型、损失与后处理：

```python
import yaml
from opendet.modeling import build_model
from opendet.losses import build_loss
from opendet.postprocess import build_post_process

cfg = yaml.safe_load(open("configs/det/openocrv2/openocrv2_det_arch.yml"))
model = build_model(cfg["Architecture"])
criterion = build_loss(cfg["Loss"])
postprocess = build_post_process(cfg["PostProcess"], {})
```

`configs/det/openocrv2/openocrv2_det_arch.yml` 是这份架构配置。
训练仍然使用 `openocrv2_det.json` 与 `tools/train_openocrv2_det.py`，
因为专用循环带有 EMA、按 step 保存和裁剪统计，共享 Trainer 目前不提供这些。

`tools/train_det.py` 是上游原文件，原样保留。它走共享 Trainer，需要符合
Trainer 数据契约的 YAML 配置，本仓库没有提供用于检测训练的这类配置。

## 与实验记录的关系

识别侧文件取自最终训练时的工作副本，除路径适配外与训练时一致。检测侧做过
结构性重构，模型定义从原自包含实现移入 `opendet/` 注册表，训练循环的数值
逻辑没有改动，只替换了模型构建方式与导入路径。

具体改动：

1. `tools/train_openocrv2_det.py`、`tools/prepare_backbone.py` 顶部加了
   `sys.path` 引导。入口从包根目录移到 `tools/` 后需要把仓库根目录加入
   导入路径。
2. 检测配置的 `basis` 从原实现的绝对路径改为 `assets/lra_totaltext_14.npz`。
3. 两个识别配置的验证集路径改为通用占位路径，训练与验证数据的具体位置由
   部署方填写。
4. 检测模型拆分：主干的 HGNetv2 与 DCNv2 合并为
   `opendet/modeling/backbones/`，原头部拆为 Neck 与 Head，损失与解码分别
   移入 `opendet/losses/` 与 `opendet/postprocess/`。原来的 ResNet 与 Swin
   分支没有进入最终训练，未收录。
5. 检测训练的数据集与辅助模块移入 `tools/data/` 与 `tools/utils/`
   （`parquet_text_dataset.py`、`lra_targets.py`、`polygon_geometry.py`、
   `crop_augmentation.py`、`basis.py`、`det_checkpoint.py`、
   `training_state.py`）。

## 规模

| 模型 | 参数量 | 训练入口 |
|---|---:|---|
| OpenOCRv2-Rec（AR） | 36.7M | `tools/train_rec.py` + `openocrv2_rec_ar.yml` |
| OpenOCRv2-Rec（CTC） | 22.0M | `tools/train_rec.py` + `openocrv2_rec_ctc.yml` |
| OpenOCRv2-Det | 9.4M | `tools/train_openocrv2_det.py` + `openocrv2_det.json` |

参数量的复算方式见 `MANIFEST.md` 末尾。
