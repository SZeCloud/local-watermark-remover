---
name: local-watermark-remover
description: 本地离线图片去水印能力；当需要无需打开浏览器，直接通过命令行对图片执行自动水印检测、MiGAN 修复、批量去水印，或将能力接入 OpenClaw 等支持 SKILL.md 的客户端时使用。
---

# 本地离线去水印

## 能力边界

这个技能提供本地图片去水印能力：

1. 使用 YOLO 模型自动检测水印区域。
2. 将检测框外扩为 mask。
3. 使用 MiGAN 模型修复 mask 区域。
4. 输出处理后的图片。

运行时不依赖网页交互。若 `models/` 中已经附带模型，则可完全离线运行；若模型缺失，脚本会按配置尝试下载。

## 快速使用

在当前仓库根目录运行：

```bash
python3 skills/local-watermark-remover/scripts/watermark_remove.py input.png -o output.png
```

首次使用如缺少依赖：

```bash
python3 -m pip install -r skills/local-watermark-remover/requirements.txt
```

批量处理目录：

```bash
python3 skills/local-watermark-remover/scripts/watermark_remove.py ./images --output-dir ./cleaned
```

只检测不修复，便于确认水印框：

```bash
python3 skills/local-watermark-remover/scripts/watermark_remove.py input.png --detect-only --save-mask
```

## 常用参数

- `-o, --output`：单文件输出路径。
- `--output-dir`：批量处理目录时的输出目录。
- `--save-mask`：额外保存自动生成的黑白 mask。
- `--detect-only`：只生成检测信息和 mask，不执行 MiGAN 修复。
- `--confidence-threshold`：YOLO 置信度阈值，默认 `0.25`。
- `--expand`：检测框外扩像素，默认 `10`。
- `--max-boxes`：最多处理几个检测框，默认 `1`；设为 `0` 表示处理所有通过阈值的框。
- `--mask`：使用外部 mask 文件跳过 YOLO 自动检测，白色区域会被修复。
- `--model-dir`：自定义模型缓存目录；也可用环境变量 `WATERMARK_MODEL_DIR`。
- `--offline`：离线模式，只允许读取本地模型，不触发下载。

## 适用建议

默认自动模式适合右下角 Logo、水印字样、半透明角标等常见图片水印。若水印没有被检测到，可以降低 `--confidence-threshold`，增大 `--expand`，或手工提供 `--mask`。

## OpenClaw 接入

如果 OpenClaw 支持加载外部 `skills/` 目录，可直接把本目录放入它的技能搜索路径中，或在客户端配置里加入本技能目录。仓库根目录附带 `openclaw.example.jsonc` 作为参考。
