# weights

检测训练的预训练主干放在这里，文件名固定为
`hgnetv2_b4_dcn_ssld_stage2.pt`。仓库不收录二进制权重，需要在使用前导出一份。

```bash
cd OpenOCRv2
python tools/prepare_backbone.py \
    --backbone hgnetv2_b4 --deformable \
    --output weights/hgnetv2_b4_dcn_ssld_stage2.pt
```

脚本会下载 timm 的 `hgnetv2_b4.ssld_stage2_ft_in1k`，截掉最后的 stage 与分类头，
插入两个零初始化的 DCNv2 残差瓶颈，然后写出完整状态。导出文件包含 430 个
tensor，其中 390 个来自预训练，40 个来自新增分支。

导出文件一旦存在就不会被覆盖。换输出路径或先手动删除。

训练时通过 `--backbone-weights` 传入该文件。只给配置而不给权重就是随机初始化，
脚本不会自动下载。续训（`--resume`）不要再传 `--backbone-weights`。
