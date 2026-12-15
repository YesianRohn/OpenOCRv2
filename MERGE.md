# OpenOCR 上游集成记录

> 以下是初始版本的历史合并笔记。独立使用本项目时，请直接参考[快速开始](./QUICKSTART.md)、[检测训练](./configs/det/openocrv2/)和[识别训练](./configs/rec/openocrv2/)。上游集成的实际改动见 [Topdu/OpenOCR#229](https://github.com/Topdu/OpenOCR/pull/229)。

本仓库以 OpenOCR 为底，改动分成两类。新增文件直接拷贝。已有文件只改了五个
注册表 `__init__.py`，逐个应用下面的补丁即可。除此之外没有删除或改写上游
文件，`tools/train_det.py` 与上游逐字节一致。

## 一、新增文件

全部为新增，路径与上游不冲突。

```
opendet/modeling/backbones/hgnetv2.py
opendet/modeling/backbones/dcnv2.py
opendet/modeling/blocks.py
opendet/modeling/necks/lra_projection.py
opendet/modeling/heads/lra_head.py
opendet/losses/lra_loss.py
opendet/postprocess/lra_postprocess.py

openrec/modeling/encoders/svtrv2_modern.py
openrec/modeling/encoders/svtrv2_lnconv_two33.py   # 若上游缺失
openrec/modeling/encoders/svtrnet.py               # 若上游缺失
openrec/modeling/decoders/modern_ar_decoder.py
openrec/preprocess/parseq_aug.py
openrec/preprocess/auto_augment.py

tools/train_openocrv2_det.py
tools/prepare_backbone.py
tools/data/parquet_text_dataset.py
tools/data/lra_targets.py
tools/data/polygon_geometry.py
tools/data/crop_augmentation.py
tools/utils/basis.py
tools/utils/det_checkpoint.py
tools/utils/training_state.py
tools/utils/mlt_dict.txt
tools/utils/__init__.py                            # 若上游缺失

configs/rec/openocrv2/openocrv2_rec_ar.yml
configs/rec/openocrv2/openocrv2_rec_ctc.yml
configs/det/openocrv2/openocrv2_det.json
configs/det/openocrv2/openocrv2_det_arch.yml
assets/lra_totaltext_14.npz
```

`openrec` 下的文件来自上游分支中已有但尚未合并到当前 master 的提交。合并前先
确认上游是否已经存在同名文件，存在则跳过。

## 二、五个注册表补丁

### opendet/modeling/backbones/\_\_init\_\_.py

```diff
 def build_backbone(config):
     # det backbone
+    from .hgnetv2 import HGNetV2
     from .repvit import RepSVTR_det
 
-    support_dict = ['RepSVTR_det']
+    support_dict = ['RepSVTR_det', 'HGNetV2']
 
     module_name = config.pop('name')
```

### opendet/modeling/necks/\_\_init\_\_.py

```diff
 def build_neck(config):
-    # det backbone
     from .db_fpn import RSEFPN
+    from .lra_projection import LRAProjection
 
-    support_dict = ['RSEFPN']
+    support_dict = ['RSEFPN', 'LRAProjection']
```

### opendet/modeling/heads/\_\_init\_\_.py

```diff
 def build_head(config):
-    # det backbone
     from .db_head import DBHead
+    from .lra_head import LRAHead
 
-    support_dict = ['DBHead']
+    support_dict = ['DBHead', 'LRAHead']
```

### opendet/losses/\_\_init\_\_.py

```diff
 name_to_module = {
     'DBLoss': '.db_loss',
+    'LRALoss': '.lra_loss',
 }
```

### opendet/postprocess/\_\_init\_\_.py

```diff
 from .db_postprocess import DBPostProcess
+from .lra_postprocess import LRAPostProcess
 
-support_dict = ['DBPostProcess']
+support_dict = ['DBPostProcess', 'LRAPostProcess']
```

## 三、不需要改的上游文件

`tools/train_det.py`、`tools/engine/trainer.py`、`tools/engine/config.py`、
`tools/data/*`、`openrec/*` 与上游一致。检测训练走 `tools/train_openocrv2_det.py`，
不改共享 Trainer。

## 四、合并后的自检

```bash
# 组件可被注册表构建
python -c "
import yaml
from opendet.modeling import build_model
from opendet.losses import build_loss
from opendet.postprocess import build_post_process
c = yaml.safe_load(open('configs/det/openocrv2/openocrv2_det_arch.yml'))
build_model(c['Architecture']); build_loss(c['Loss'])
build_post_process(c['PostProcess'], {})
"

# 识别模型可构建
python -c "
from tools.engine.config import Config
from openrec.modeling import build_model
from openrec.postprocess import build_post_process
c = Config('configs/rec/openocrv2/openocrv2_rec_ar.yml').cfg
pp = build_post_process(c['PostProcess'], c['Global'])
c['Architecture']['Decoder']['out_channels'] = pp.get_character_num()
build_model(c['Architecture'])
"
```

两条命令都依赖 `requirements.txt`。检测一条需要 `timm==1.0.30`。

## 五、已知差异

- 配置中的数据路径是通用占位路径，不含任何具体数据集。合并到上游时按部署
  环境填写。
- 识别训练配置只保留三语主干目录，完整数据混合未包含。
- 新检查点写入 `openocrv2-det-single-head-1` 与 `openocrv2-det-backbone`。
  训练入口仍接受旧的 `unitd-single-head-1`，已训练权重可以直接恢复。
