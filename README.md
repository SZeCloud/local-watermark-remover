# 本地离线去水印能力

当前目录已经封装了一套不依赖网页交互的本地去水印能力，核心技能位于：

```text
skills/local-watermark-remover/
```

## 是否依赖网站

不依赖网页交互，也不需要打开浏览器。

当前能力只在两种情况下访问网络：

1. 你没有随包提供模型文件。
2. 首次运行时需要下载 `yolo.onnx` 和 `migan.onnx`。

如果 `skills/local-watermark-remover/models/` 中已经带上模型，就可以完全离线运行。

## 安装依赖

建议使用独立虚拟环境。注意：如果项目位于 Windows 挂载盘 `/mnt/d`，虚拟环境安装大量 Python 小文件会比较慢；也可以把虚拟环境建在 Linux 本地目录，然后通过 `WATERMARK_PYTHON` 指向它。

```bash
python3 -m venv .venv-watermark
.venv-watermark/bin/python -m pip install -r skills/local-watermark-remover/requirements.txt
```

## 单张图片

```bash
WATERMARK_PYTHON=.venv-watermark/bin/python ./watermark-remove input.png -o output.png
```

如果依赖安装在系统 Python 中，也可以直接：

```bash
./watermark-remove input.png -o output.png
```

## 批量目录

```bash
WATERMARK_PYTHON=.venv-watermark/bin/python ./watermark-remove ./images --output-dir ./cleaned
```

## 调试检测结果

```bash
WATERMARK_PYTHON=.venv-watermark/bin/python ./watermark-remove input.png --detect-only --save-mask
```

## 完全离线

如果模型已经放在 `skills/local-watermark-remover/models/` 中，可以显式开启离线模式：

```bash
WATERMARK_PYTHON=.venv-watermark/bin/python ./watermark-remove input.png -o output.png --offline
```

## OpenClaw

仓库根目录附带：

```text
openclaw.example.jsonc
```

用途：

1. 作为 OpenClaw 加载外部技能目录的示例配置。
2. 作为分发时的最小接入说明。

如果对方的 OpenClaw 支持追加技能目录，只需要把本仓库中的 `skills/` 目录加入它的技能搜索路径即可。
