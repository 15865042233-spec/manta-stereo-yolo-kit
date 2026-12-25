"""纯双目录像、YOLO 微调、验收和安装入口。"""

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import sys
import time
from itertools import count, zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
IMAGE_SIZE = (1280, 1280)
INFERENCE_BATCH = 4
PAIR_SHAPE = (720, 2560, 3)
SINGLE_SHAPE = (720, 1280, 3)
VESSEL = {0: "vessel"}
OPERATIONAL_CONFIDENCE = 0.60
DARK_THRESHOLD = 62.0


def left_image(pair, rotation, stereo=None):
    if pair is None or pair.shape != PAIR_SHAPE:
        raise ValueError("需要 2560×720 左右并排的双目彩色帧")
    left = stereo.rectify_left(pair) if stereo else pair[:, :1280]
    return cv2.rotate(left, cv2.ROTATE_180) if rotation == 180 else np.ascontiguousarray(left)


def intersection_over_union(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = w * h
    return area / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area) if area else 0.0


def score_frames(truth, predictions):
    score = {"misses": 0, "false_positives": 0, "targets": 0}
    for expected, detected in zip_longest(truth, predictions):
        if expected is None or detected is None:
            raise ValueError("参考帧与预测帧数量不一致")
        unclaimed = list(expected)
        for box in detected:
            if unclaimed:
                best = max(range(len(unclaimed)), key=lambda index: intersection_over_union(box, unclaimed[index]))
                if intersection_over_union(box, unclaimed[best]) >= 0.5:
                    unclaimed.pop(best)
                    continue
            score["false_positives"] += 1
        score["misses"] += len(unclaimed)
        score["targets"] += len(expected)
    return score


def improved(current, candidate):
    before = (current["misses"], current["false_positives"])
    after = (candidate["misses"], candidate["false_positives"])
    return after != before and all(new <= old for old, new in zip(before, after))


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def _iou(a, b):
    left = max(a[0], b[0])
    top = max(a[1], b[1])
    right = min(a[2], b[2])
    bottom = min(a[3], b[3])
    inter = max(0.0, right - left) * max(0.0, bottom - top)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter)


def _dark_enhance(image):
    """Select one low-light transform for all views of a frame."""
    brightness = float(image[180:450:4, ::4].mean())
    if brightness > DARK_THRESHOLD:
        return image, "none", brightness
    if brightness < 42.0:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(
            clipLimit=2.0, tileGridSize=(12, 8)
        ).apply(lab[:, :, 0])
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), "clahe", brightness
    lut = np.uint8((np.arange(256) / 255.0) ** 0.64 * 255)
    return cv2.LUT(image, lut), "gamma", brightness


def inference_views(image):
    """Build four fixed-size views for one 1280x720 upright eye frame.

    A fixed batch keeps TensorRT at batch four. Dark frames use one selected
    enhancement branch, avoiding the previous light512 plus night384 fan-out.
    """
    if image is None or image.shape != SINGLE_SHAPE or image.dtype != np.uint8:
        raise ValueError("需要 1280×720 BGR 单目彩色帧")
    enhanced, enhancement, brightness = _dark_enhance(image)
    views = [
        (cv2.copyMakeBorder(enhanced, 280, 280, 0, 0, cv2.BORDER_CONSTANT, value=(114,) * 3),
         0, -280, 1.0),
    ]
    y = 40
    for x in (0, 320, 640):
        crop = enhanced[y:y + 640, x:x + 640]
        views.append((cv2.resize(crop, IMAGE_SIZE, interpolation=cv2.INTER_LINEAR), x, y, .5))
    assert len(views) == INFERENCE_BATCH
    return views, enhancement, brightness


def _merge_detections(detections, threshold=.50, limit=3):
    """Merge overlapping full-frame and tiled predictions."""
    pending = sorted(detections, key=lambda row: -row[4])
    merged = []
    while pending and len(merged) < limit:
        seed = pending.pop(0)
        group = [seed]
        keep = []
        for row in pending:
            if _iou(seed, row) >= threshold:
                group.append(row)
            else:
                keep.append(row)
        pending = keep
        weights = np.asarray([row[4] ** 2 for row in group], dtype=np.float64)
        boxes = np.asarray([row[:4] for row in group], dtype=np.float64)
        box = np.average(boxes, axis=0, weights=weights)
        merged.append((*box.tolist(), float(max(row[4] for row in group))))
    return sorted(merged, key=lambda row: -row[4])


def labeled_images(folder):
    images = folder / "images"
    samples = []
    for path in sorted(images.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        label = folder / "labels" / path.relative_to(images).with_suffix(".txt")
        if not label.is_file():
            raise ValueError(f"缺少标注 {label}，确认无船的画面请配空白标注")
        boxes = []
        for line in label.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 5 or fields[0] != "0":
                raise ValueError(f"只接受类别 0 和四个 YOLO 坐标：{label}")
            cx, cy, w, h = map(float, fields[1:])
            box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
            if w <= 0 or h <= 0 or any(not -0.000002 <= coord <= 1.000002 for coord in box):
                raise ValueError(f"标注框越界或无效：{label}")
            boxes.append(box)
        samples.append((path.resolve(), boxes))
    if not samples:
        raise ValueError(f"找不到图片：{images}")
    return samples


def check_holdout(training, acceptance):
    train_hashes = {digest(path) for path, _ in training}
    for path, _ in acceptance:
        if digest(path) in train_hashes:
            raise ValueError(f"训练集和验收集包含重复图像：{path}")


class Registry:
    def __init__(self, root):
        self.root = root
        self.pointer = root / "active.json"
        self.versions = root / "versions"

    def active(self):
        if not self.pointer.exists():
            return None
        version = json.loads(self.pointer.read_text(encoding="utf-8"))["version"]
        if len(version) != 32 or any(char not in "0123456789abcdef" for char in version):
            raise ValueError("active.json 中的版本无效")
        path = self.versions / version / "vessel.pt"
        if not path.is_file() or not path.with_suffix(".engine").is_file():
            raise FileNotFoundError(f"当前版本缺少权重或引擎：{path.parent}")
        return path

    def activate(self, source, build, accept=None, *, expected=None):
        self.versions.mkdir(parents=True, exist_ok=True)
        # A separate lock file makes the final compare-and-swap safe across launchers.
        version = uuid4().hex
        with TemporaryDirectory(dir=self.versions) as scratch:
            staged = Path(scratch) / version
            staged.mkdir()
            weights = staged / "vessel.pt"
            shutil.copyfile(source, weights)
            build(weights)
            engine = weights.with_suffix(".engine")
            if not engine.is_file() or not engine.stat().st_size:
                raise RuntimeError("没有生成可用的 TensorRT 引擎")
            if accept is not None and not accept(engine):
                return None
            lock = self.root / ".activation.lock"
            with lock.open("a+b") as handle:
                lock_file(handle)
                if self.active() != expected:
                    raise RuntimeError("训练期间上线版本已变化，请重新验证候选")
                final = self.versions / version
                staged.rename(final)
                pending = Path(scratch) / "active.json"
                pending.write_text(json.dumps({"version": version}) + "\n", encoding="utf-8")
                os.replace(pending, self.pointer)
        return final / weights.name


def lock_file(handle):
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
    else:
        import fcntl

        fcntl.flock(handle, fcntl.LOCK_EX)


def load_checkpoint(path):
    from ultralytics import YOLO

    model = YOLO(str(path))
    if model.task != "detect" or len(model.names) != 1 or model.names.get(0) not in {
        "vessel", "black_model_speedboat", "black_speedboat",
    }:
        raise ValueError(f"权重需要是单类别小黑船检测模型（类别 0）：{model.names}")
    return model


class Detector:
    def __init__(self, path, confidence):
        from ultralytics import YOLO

        self.model = YOLO(str(path), task="detect")
        self.confidence = confidence
        self.last_timing = {
            "views": 0, "enhancement": "none", "brightness": None,
            "preprocess_ms": 0.0, "inference_ms": 0.0,
            "postprocess_ms": 0.0, "total_ms": 0.0,
        }

    def __call__(self, image):
        started = time.perf_counter()
        views, enhancement, brightness = inference_views(image)
        preprocess_done = time.perf_counter()
        results = self.model.predict(
            [view[0] for view in views], imgsz=IMAGE_SIZE, batch=INFERENCE_BATCH,
            rect=False, conf=0.001, iou=0.70, max_det=100, device=0, verbose=False,
        )
        inference_done = time.perf_counter()
        if len(results) != len(views):
            raise ValueError(f"批量推理返回数量异常：期望 {len(views)}，收到 {len(results)}")
        candidates = []
        for result, (_, offset_x, offset_y, scale) in zip(results, views, strict=True):
            if result.names != VESSEL:
                raise ValueError(f"推理引擎类别应为 0 vessel，收到 {result.names}")
            for row in result.boxes.data.cpu().tolist():
                x1, y1, x2, y2, confidence, category = row
                if category != 0 or not all(map(math.isfinite, row)):
                    continue
                box = [x1 * scale + offset_x, y1 * scale + offset_y,
                       x2 * scale + offset_x, y2 * scale + offset_y]
                box[0] = max(0.0, min(1280.0, box[0]))
                box[1] = max(0.0, min(720.0, box[1]))
                box[2] = max(0.0, min(1280.0, box[2]))
                box[3] = max(0.0, min(720.0, box[3]))
                if box[2] <= box[0] or box[3] <= box[1]:
                    continue
                # A tile-edge box can be truncated. The full-frame view remains
                # available, so do not let the partial tile dominate fusion.
                if scale < 1.0 and (
                    (offset_x > 0 and box[0] <= offset_x + 3) or
                    (offset_x + 640 < 1280 and box[2] >= offset_x + 637) or
                    box[1] <= offset_y + 3 or box[3] >= offset_y + 637
                ):
                    continue
                candidates.append((*box, float(confidence)))
        fused = _merge_detections(candidates)
        postprocess_done = time.perf_counter()
        self.last_timing = {
            "views": len(views), "enhancement": enhancement,
            "brightness": round(brightness, 2),
            "preprocess_ms": round((preprocess_done - started) * 1000, 2),
            "inference_ms": round((inference_done - preprocess_done) * 1000, 2),
            "postprocess_ms": round((postprocess_done - inference_done) * 1000, 2),
            "total_ms": round((postprocess_done - started) * 1000, 2),
        }
        return [((x1, y1, x2, y2), score) for x1, y1, x2, y2, score in fused
                if score >= self.confidence]


def release_gpu():
    import torch

    gc.collect()
    torch.cuda.empty_cache()


class ActiveDetector:
    def __init__(self, registry, weights):
        self.registry = registry
        self.weights = self.seen = weights
        self.detector = Detector(weights.with_suffix(".engine"), OPERATIONAL_CONFIDENCE)
        self.next_check = 0.0

    def __call__(self, image):
        now = time.monotonic()
        if now >= self.next_check:
            self.next_check = now + 1
            selected = self.registry.active()
            if selected is not None and selected != self.seen:
                self.seen = selected
                self.detector = None
                release_gpu()
                try:
                    replacement = Detector(selected.with_suffix(".engine"), OPERATIONAL_CONFIDENCE)
                    detections = replacement(image)
                except Exception as error:
                    print(f"新引擎加载失败，恢复预览版本：{error}", file=sys.stderr, flush=True)
                    replacement = None
                else:
                    self.detector = replacement
                    self.weights = selected
                    return detections
                release_gpu()
                self.detector = Detector(self.weights.with_suffix(".engine"), OPERATIONAL_CONFIDENCE)
        return self.detector(image)

    @property
    def last_timing(self):
        return getattr(self.detector, "last_timing", None)


def build_engine(weights):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("需要与 JetPack 匹配并启用 CUDA 的 Jetson PyTorch")
    model = load_checkpoint(weights)
    model.model.names = VESSEL.copy()
    model.save(str(weights))
    output = Path(model.export(
        format="engine", imgsz=IMAGE_SIZE, device=0, batch=INFERENCE_BATCH,
        half=True, dynamic=False, nms=False, workspace=1.0,
    )).resolve()
    target = weights.with_suffix(".engine").resolve()
    if output != target:
        shutil.move(output, target)
    del model
    release_gpu()
    Detector(target, OPERATIONAL_CONFIDENCE)(np.zeros((720, 1280, 3), dtype=np.uint8))
    release_gpu()
    target.with_suffix(".onnx").unlink(missing_ok=True)


def install(args, registry):
    if registry.active() is not None:
        raise ValueError("已有上线模型。把外部训练好的 .pt 交给 candidate 做新旧对比")
    if args.weights.suffix.lower() != ".pt" or not args.weights.is_file():
        raise FileNotFoundError(f"请放入已训练的 YOLO 权重：{args.weights}")
    return registry.activate(args.weights, build_engine)


def open_capture(video, camera):
    if camera:
        from stereo_depth_probe import open_camera

        return open_camera(camera)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"无法读取双目录像：{video}")
    return capture


def stereo_probe(calibration):
    if calibration:
        from stereo_depth_probe import StereoProbe

        return StereoProbe(calibration)
    return None


def prepare(args, weights):
    stereo = stereo_probe(args.calibration)
    detect = Detector(weights.with_suffix(".engine"), args.confidence)
    capture = open_capture(args.video, None)
    images, labels = args.train_dir / "images", args.train_dir / "labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    identifier = digest(args.video)[:20]
    scanned = saved = reused = 0
    next_sample = 0.0
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("录像没有有效的帧率")
        for index in count():
            ok, pair = capture.read() if index >= next_sample else (capture.grab(), None)
            if not ok:
                break
            if pair is None:
                continue
            next_sample = index + max(1.0, fps / args.samples_per_second)
            scanned += 1
            key = f"{identifier}_{index:08d}"
            image_path, label_path = images / f"{key}.jpg", labels / f"{key}.txt"
            if image_path.is_file() and label_path.is_file():
                reused += 1
                continue
            left = left_image(pair, args.rotate, stereo)
            boxes = detect(left)
            if not boxes:
                continue
            h, w = left.shape[:2]
            lines = []
            for (x1, y1, x2, y2), _ in boxes:
                lines.append(f"0 {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}")
            if not cv2.imwrite(str(image_path), left):
                raise OSError(f"写入样本失败：{image_path}")
            label_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            saved += 1
    finally:
        capture.release()
    if not scanned:
        raise ValueError("录像中没有可读取的双目视频帧")
    print(json.dumps({"frames_sampled": scanned, "new_labels": saved, "existing_labels": reused}))
    return saved + reused


def evaluate(engine, acceptance):
    detect = Detector(engine, OPERATIONAL_CONFIDENCE)
    truth, predictions = [], []
    for path, boxes in acceptance:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"无法读取验收图像：{path}")
        h, w = image.shape[:2]
        truth.append(boxes)
        predictions.append([(x1/w, y1/h, x2/w, y2/h) for (x1, y1, x2, y2), _ in detect(image)])
    return score_frames(truth, predictions)


def assess_and_activate(source, registry, current, acceptance):
    baseline = evaluate(current.with_suffix(".engine"), acceptance)
    release_gpu()

    def accept(engine):
        candidate = evaluate(engine, acceptance)
        won = improved(baseline, candidate)
        print(json.dumps({"current": baseline, "candidate": candidate, "passed_validation": won}))
        return won

    return registry.activate(source, build_engine, accept, expected=current)


def train(args, registry, current, acceptance):
    training = labeled_images(args.train_dir)
    if not any(boxes for _, boxes in training):
        raise ValueError("训练集至少要包含一张带小黑船框的图像")
    check_holdout(training, acceptance)
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("训练需要启用 CUDA 的 PyTorch")
    with TemporaryDirectory(dir=registry.root) as scratch:
        work = Path(scratch)
        listing = work / "train.txt"
        listing.write_text("\n".join(path.as_posix() for path, _ in training) + "\n", encoding="utf-8")
        data = work / "data.yaml"
        # Ultralytics requires a val entry. Its final training check uses this list.
        # Acceptance uses separately labeled images and the final checkpoint.
        data.write_text(json.dumps({
            "path": work.as_posix(), "train": "train.txt", "val": "train.txt", "names": VESSEL,
        }, ensure_ascii=False), encoding="utf-8")
        model = load_checkpoint(current)
        model.train(
            data=str(data), epochs=args.epochs, imgsz=IMAGE_SIZE[0], batch=args.batch, amp=True,
            workers=0, cache=False, val=False, plots=False, device=0,
            project=str(work), name="training", exist_ok=True,
        )
        candidate = Path(model.trainer.last)
        del model
        release_gpu()
        return assess_and_activate(candidate, registry, current, acceptance)


def measure_box(stereo, pair, box, rotation):
    w, h = stereo.work_size
    x1, y1, x2, y2 = box
    if rotation == 180:
        x1, y1, x2, y2 = w - x2, h - y2, w - x1, h - y1
    mx, my = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
    left, top = max(0, math.ceil(x1 + mx)), max(0, math.ceil(y1 + my))
    right, bottom = min(w, math.floor(x2 - mx)), min(h, math.floor(y2 - my))
    if right <= left or bottom <= top:
        return None
    region = np.mgrid[top:bottom, left:right]
    xyz = stereo.measure_disparities(*stereo.disparities(pair), region=region)
    return math.hypot(*xyz) if xyz is not None else None


def preview(args, registry, weights):
    stereo = stereo_probe(args.calibration)
    detect = ActiveDetector(registry, weights)
    capture = open_capture(args.video, args.camera)
    count = 0
    try:
        while args.frames is None or count < args.frames:
            ok, pair = capture.read()
            if not ok:
                if args.camera or count == 0:
                    raise RuntimeError("双目视频源读帧失败")
                break
            left = left_image(pair, args.rotate, stereo)
            boxes = detect(left)
            box, confidence = boxes[0] if boxes else (None, None)
            distance = measure_box(stereo, pair, box, args.rotate) if box and stereo else None
            print(json.dumps({"frame": count, "box": box, "confidence": confidence,
                              "range_m": distance, "timing_ms": detect.last_timing}), flush=True)
            count += 1
            if args.show:
                if box:
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(left, (x1, y1), (x2, y2), (75, 210, 70), 2)
                    label = f"vessel {confidence:.2f}" + (f" {distance:.2f} m" if distance is not None else "")
                    cv2.putText(left, label, (x1, max(y1 - 5, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (75, 210, 70), 2)
                cv2.imshow("Manta stereo - left", left)
                if cv2.waitKey(1) & 255 in (27, ord("q")):
                    break
    finally:
        capture.release()
        if args.show:
            cv2.destroyAllWindows()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status")
    for name in ("install", "candidate"):
        command = commands.add_parser(name)
        command.add_argument("--weights", type=Path)
        if name == "candidate":
            command.add_argument("--acceptance", type=Path)
    prepare_parser = commands.add_parser("prepare")
    train_parser = commands.add_parser("train")
    learn_parser = commands.add_parser("learn")
    for command in (prepare_parser, train_parser, learn_parser):
        command.add_argument("--train-dir", type=Path)
    for command in (prepare_parser, learn_parser):
        command.add_argument("--video", type=Path, required=True)
        command.add_argument("--samples-per-second", type=float, default=1.0)
        command.add_argument("--confidence", type=float, default=0.85)
    for command in (train_parser, learn_parser):
        command.add_argument("--acceptance", type=Path)
        command.add_argument("--epochs", type=int, default=5)
        command.add_argument("--batch", type=int, default=1)
    preview_parser = commands.add_parser("preview")
    source = preview_parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", type=Path)
    source.add_argument("--camera")
    preview_parser.add_argument("--frames", type=int)
    preview_parser.add_argument("--show", action="store_true")
    for command in (prepare_parser, learn_parser, preview_parser):
        command.add_argument("--rotate", type=int, choices=(0, 180), default=180)
        command.add_argument("--calibration", type=Path)
    return parser.parse_args()


def main():
    args = parse_args()
    cv2.setNumThreads(1)
    root = args.root.resolve()
    registry = Registry(root)
    current = registry.active()
    bundled_calibration = root / "calibration.npz"
    if args.command in ("prepare", "learn", "preview") and args.calibration is None and bundled_calibration.is_file():
        args.calibration = bundled_calibration
    if args.command == "status":
        print(json.dumps({"weights": str(current) if current else None,
                          "engine": str(current.with_suffix(".engine")) if current else None}))
        return
    if args.command in ("install", "candidate", "preview"):
        args.weights = getattr(args, "weights", None) or root / "inbox" / "best.pt"
    if args.command == "install":
        print(install(args, registry).with_suffix(".engine"))
        return
    if args.command == "preview" and current is None:
        current = install(args, registry)
    if current is None:
        raise ValueError("请先将初始权重放入 inbox/best.pt 并执行 install")
    if args.command == "preview":
        if args.frames is not None and args.frames < 1:
            raise ValueError("--frames 必须大于零")
        preview(args, registry, current)
        return
    if args.command in ("prepare", "train", "learn"):
        args.train_dir = args.train_dir or root / "data" / "train"
    if args.command in ("prepare", "learn"):
        if not (math.isfinite(args.samples_per_second) and args.samples_per_second > 0 and 0 < args.confidence <= 1):
            raise ValueError("抽帧速度必须大于零，置信度必须在 (0, 1] 内")
    if args.command == "prepare":
        prepare(args, current)
        return
    acceptance = labeled_images(args.acceptance or root / "data" / "acceptance")
    if not any(boxes for _, boxes in acceptance):
        raise ValueError("验收集至少要包含一张已确认有船的图像")
    if args.command == "candidate":
        if args.weights.suffix.lower() != ".pt" or not args.weights.is_file():
            raise FileNotFoundError(f"找不到候选 .pt 权重：{args.weights}")
        selected = assess_and_activate(args.weights, registry, current, acceptance)
    else:
        if args.epochs < 1 or args.batch < 1:
            raise ValueError("训练轮数和 batch 必须大于零")
        if args.command == "learn" and not prepare(args, current):
            print("该录像没有筛出可用标注，继续监听后续录像")
            return
        selected = train(args, registry, current, acceptance)
    print(json.dumps({"activated": str(selected) if selected else None}))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(str(error))
