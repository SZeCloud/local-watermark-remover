#!/usr/bin/env python3
"""本地离线图片去水印 CLI。"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

try:
    import numpy as np
    import onnxruntime as ort
    from PIL import Image
except ImportError as exc:  # pragma: no cover - 依赖缺失时给用户明确指引
    print(
        "缺少运行依赖，请先执行：\n"
        "python3 -m pip install -r skills/local-watermark-remover/requirements.txt\n"
        f"原始错误：{exc}",
        file=sys.stderr,
    )
    raise SystemExit(2)


SKILL_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = Path(
    os.environ.get("WATERMARK_MODEL_DIR")
    or os.environ.get("CLEARCAT_MODEL_DIR")
    or (SKILL_DIR / "models")
)
YOLO_URL = "https://download.lingxiangtools.top/%E5%8E%BB%E6%B0%B4%E5%8D%B0/yolo.onnx"
MIGAN_URL = "https://download.lingxiangtools.top/%E5%8E%BB%E6%B0%B4%E5%8D%B0/migan.onnx"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


@dataclass
class Detection:
    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int = 0


def log(message: str, quiet: bool = False) -> None:
    if not quiet:
        print(message, file=sys.stderr)


def ensure_model(path: Path, url: str, quiet: bool = False, offline: bool = False) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return path
    if offline:
        raise FileNotFoundError(f"离线模式下未找到本地模型：{path}")

    log(f"正在下载模型：{path.name}", quiet)
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/121.0.0.0 Safari/537.36"
            ),
            "Accept": "application/octet-stream,*/*",
            "Referer": "https://clear.lingxiangtools.top/",
            "Origin": "https://clear.lingxiangtools.top",
        },
    )
    with tempfile.NamedTemporaryFile(delete=False, dir=str(path.parent), suffix=".download") as tmp:
        tmp_path = Path(tmp.name)
        with urllib.request.urlopen(request, timeout=120) as response:
            total = int(response.headers.get("content-length") or 0)
            downloaded = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                tmp.write(chunk)
                downloaded += len(chunk)
                if total:
                    percent = downloaded / total * 100
                    log(f"\r{path.name}: {percent:5.1f}%", quiet)
    tmp_path.replace(path)
    log(f"模型已缓存：{path}", quiet)
    return path


def make_session(model_path: Path) -> ort.InferenceSession:
    providers = ["CPUExecutionProvider"]
    return ort.InferenceSession(str(model_path), providers=providers)


def resample(name: str) -> int:
    enum = getattr(Image, "Resampling", Image)
    return getattr(enum, name)


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGBA") if image.mode == "RGBA" else image.convert("RGB")


def letterbox(image: Image.Image, size: int = 640) -> tuple[np.ndarray, float, int, int]:
    width, height = image.size
    scale = min(size / width, size / height)
    resized_width = round(width * scale)
    resized_height = round(height * scale)
    pad_x = round((size - resized_width) / 2)
    pad_y = round((size - resized_height) / 2)

    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    resized = image.convert("RGB").resize((resized_width, resized_height), resample("BILINEAR"))
    canvas.paste(resized, (pad_x, pad_y))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))[None, ...]
    return chw.astype(np.float32), scale, pad_x, pad_y


def pick_yolo_output(outputs: list[np.ndarray]) -> np.ndarray:
    for output in outputs:
        arr = np.asarray(output)
        if arr.ndim == 3 and 5 in arr.shape:
            return arr
    raise RuntimeError("未找到 YOLO 检测输出张量")


def decode_yolo(
    session: ort.InferenceSession,
    image: Image.Image,
    input_size: int,
    confidence_threshold: float,
    max_boxes: int,
) -> list[Detection]:
    tensor, scale, pad_x, pad_y = letterbox(image, input_size)
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: tensor})
    raw = pick_yolo_output(outputs)

    if raw.shape[0] == 1:
        raw = raw[0]
    if raw.shape[0] == 5:
        data = raw
        count = raw.shape[1]
    elif raw.shape[-1] == 5:
        data = raw.T
        count = raw.shape[0]
    else:
        raise RuntimeError(f"无法识别 YOLO 输出形状：{raw.shape}")

    detections: list[Detection] = []
    width, height = image.size
    for index in range(count):
        x, y, box_w, box_h, confidence = [float(data[row, index]) for row in range(5)]
        if confidence < confidence_threshold:
            continue
        x1 = (x - box_w / 2 - pad_x) / scale
        y1 = (y - box_h / 2 - pad_y) / scale
        x2 = (x + box_w / 2 - pad_x) / scale
        y2 = (y + box_h / 2 - pad_y) / scale
        detections.append(
            Detection(
                bbox=(
                    max(0.0, min(float(width), x1)),
                    max(0.0, min(float(height), y1)),
                    max(0.0, min(float(width), x2)),
                    max(0.0, min(float(height), y2)),
                ),
                confidence=confidence,
            )
        )

    detections.sort(key=lambda item: item.confidence, reverse=True)
    if max_boxes > 0:
        detections = detections[:max_boxes]
    return detections


def mask_from_detections(
    detections: Iterable[Detection],
    size: tuple[int, int],
    expand: int,
) -> Image.Image:
    width, height = size
    mask = Image.new("L", (width, height), 0)
    pixels = np.asarray(mask, dtype=np.uint8).copy()
    for detection in detections:
        x1, y1, x2, y2 = detection.bbox
        left = max(0, int(np.floor(x1 - expand)))
        top = max(0, int(np.floor(y1 - expand)))
        right = min(width, int(np.ceil(x2 + expand)))
        bottom = min(height, int(np.ceil(y2 + expand)))
        if right > left and bottom > top:
            pixels[top:bottom, left:right] = 255
    return Image.fromarray(pixels, mode="L")


def prepare_migan_inputs(image: Image.Image, mask: Image.Image, size: int = 512) -> tuple[np.ndarray, np.ndarray]:
    resized_image = image.convert("RGB").resize((size, size), resample("BILINEAR"))
    resized_mask = mask.convert("L").resize((size, size), resample("NEAREST"))

    image_tensor = np.transpose(np.asarray(resized_image, dtype=np.uint8), (2, 0, 1))[None, ...]
    mask_arr = np.asarray(resized_mask, dtype=np.uint8)
    # 网页流程会反转 mask：背景为 255，需要修复的水印区域为 0。
    processed_mask = np.where(255 - mask_arr < 255, 0, 255).astype(np.uint8)
    mask_tensor = processed_mask[None, None, ...]
    return image_tensor, mask_tensor


def decode_migan_output(output: np.ndarray) -> Image.Image:
    arr = np.asarray(output)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] == 3:
        arr = np.transpose(arr, (1, 2, 0))
    elif arr.ndim == 3 and arr.shape[-1] == 3:
        pass
    else:
        raise RuntimeError(f"无法识别 MiGAN 输出形状：{arr.shape}")

    if arr.dtype == np.uint8:
        out = arr
    else:
        arr = arr.astype(np.float32)
        if float(np.nanmin(arr)) >= -1.0 and float(np.nanmax(arr)) <= 1.0:
            out = np.rint((arr * 0.5 + 0.5) * 255.0)
        else:
            out = np.rint(arr * 255.0)
        out = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")


def run_migan(session: ort.InferenceSession, image: Image.Image, mask: Image.Image) -> Image.Image:
    image_tensor, mask_tensor = prepare_migan_inputs(image, mask)
    inputs = session.get_inputs()
    feed: dict[str, np.ndarray] = {}
    if len(inputs) >= 2:
        feed[inputs[0].name] = image_tensor
        feed[inputs[1].name] = mask_tensor
    else:
        feed["image"] = image_tensor
        feed["mask"] = mask_tensor
    output = session.run(None, feed)[0]
    repaired = decode_migan_output(output).resize(image.size, resample("BILINEAR"))

    base = image.convert("RGBA")
    repaired_rgba = repaired.convert("RGBA")
    mask_binary = mask.convert("L").point(lambda value: 255 if value > 128 else 0)
    base.paste(repaired_rgba, (0, 0), mask_binary)
    return base.convert("RGB")


def default_output_path(input_path: Path, output_dir: Path | None) -> Path:
    target_dir = output_dir if output_dir else input_path.parent
    return target_dir / f"{input_path.stem}_watermark_removed.png"


def iter_images(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(item for item in path.rglob("*") if item.suffix.lower() in IMAGE_SUFFIXES)
    raise FileNotFoundError(f"输入路径不存在：{path}")


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def process_one(
    input_path: Path,
    output_path: Path,
    args: argparse.Namespace,
    yolo_session: ort.InferenceSession | None,
    migan_session: ort.InferenceSession | None,
) -> dict[str, object]:
    image = load_rgb(input_path)
    if args.mask:
        mask = Image.open(args.mask).convert("L").resize(image.size, resample("NEAREST"))
        detections: list[Detection] = []
    else:
        if yolo_session is None:
            raise RuntimeError("内部错误：未初始化 YOLO 会话")
        detections = decode_yolo(
            yolo_session,
            image,
            input_size=args.input_size,
            confidence_threshold=args.confidence_threshold,
            max_boxes=args.max_boxes,
        )
        mask = mask_from_detections(detections, image.size, args.expand)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path = output_path.with_name(f"{output_path.stem}_mask.png")
    meta_path = output_path.with_name(f"{output_path.stem}_meta.json")

    if args.save_mask or args.detect_only:
        mask.save(mask_path)

    if args.detect_only:
        result_image = image.convert("RGB")
        result_image.save(output_path)
    elif np.asarray(mask).max() == 0:
        log(f"未检测到水印，复制原图：{input_path}", args.quiet)
        image.convert("RGB").save(output_path)
    else:
        if migan_session is None:
            raise RuntimeError("内部错误：未初始化 MiGAN 会话")
        result_image = run_migan(migan_session, image, mask)
        result_image.save(output_path)

    meta = {
        "input": str(input_path),
        "output": str(output_path),
        "mask": str(mask_path) if (args.save_mask or args.detect_only) else None,
        "detections": [
            {
                "bbox": [round(value, 3) for value in detection.bbox],
                "confidence": round(detection.confidence, 6),
                "class_id": detection.class_id,
            }
            for detection in detections
        ],
        "detect_only": bool(args.detect_only),
        "used_external_mask": bool(args.mask),
    }
    write_json(meta_path, meta)
    return meta


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="本地离线图片去水印 CLI")
    parser.add_argument("input", type=Path, help="输入图片或图片目录")
    parser.add_argument("-o", "--output", type=Path, help="单文件输出路径")
    parser.add_argument("--output-dir", type=Path, help="批量输出目录")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR, help="模型缓存目录")
    parser.add_argument("--mask", type=Path, help="外部 mask 图片，白色区域会被修复")
    parser.add_argument("--save-mask", action="store_true", help="保存自动生成的 mask")
    parser.add_argument("--detect-only", action="store_true", help="只检测并保存 mask，不执行修复")
    parser.add_argument("--input-size", type=int, default=640, help="YOLO 输入尺寸")
    parser.add_argument("--confidence-threshold", type=float, default=0.25, help="YOLO 置信度阈值")
    parser.add_argument("--expand", type=int, default=10, help="检测框外扩像素")
    parser.add_argument("--max-boxes", type=int, default=1, help="最多处理的检测框数量，0 表示全部")
    parser.add_argument("--offline", action="store_true", help="离线模式，只使用本地模型，不触发下载")
    parser.add_argument("--quiet", action="store_true", help="减少日志输出")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    inputs = iter_images(args.input)
    if not inputs:
        raise RuntimeError("未找到可处理的图片")
    if args.output and len(inputs) > 1:
        raise RuntimeError("目录批量处理请使用 --output-dir，不要使用 --output")

    model_dir = args.model_dir
    yolo_session = None
    migan_session = None
    if not args.mask:
        yolo_path = ensure_model(model_dir / "yolo.onnx", YOLO_URL, args.quiet, args.offline)
        yolo_session = make_session(yolo_path)
    if not args.detect_only:
        migan_path = ensure_model(model_dir / "migan.onnx", MIGAN_URL, args.quiet, args.offline)
        migan_session = make_session(migan_path)

    results = []
    for input_path in inputs:
        output_path = args.output or default_output_path(input_path, args.output_dir)
        log(f"正在处理：{input_path}", args.quiet)
        result = process_one(input_path, output_path, args, yolo_session, migan_session)
        results.append(result)
        log(f"已输出：{output_path}", args.quiet)

    print(json.dumps(results if len(results) > 1 else results[0], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("已取消", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"处理失败：{exc}", file=sys.stderr)
        raise SystemExit(1)
