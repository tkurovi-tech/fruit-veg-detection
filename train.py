"""Train the Roboflow fruit and vegetable detector on a Windows NVIDIA laptop.

Open this single file in VS Code and choose Run Python File in Terminal.
First run: paste the Roboflow command into the hidden prompt when asked.
The script builds its own environment and stores results under ~/FruitVeg.
Run again to continue an interrupted job. Change RUN_NAME for a fresh model.
"""
from __future__ import annotations
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from getpass import getpass
from pathlib import Path

# The normal run requires no edits.
EPOCHS = 30
BATCH = 8
IMAGE_SIZE = 640
RUN_NAME = "fruit_veg"
BASE = Path.home() / "FruitVeg"
ARCHIVE = BASE / "roboflow.zip"
DATASET = BASE / "dataset"
RUNS = BASE / "runs"
SCRIPT = Path(__file__).resolve()
ENV = BASE / ".venv"
PYTHON = ENV / "Scripts" / "python.exe"
CUDA_INDEX = "https://download.pytorch.org/whl/cu126"
TORCH = "2.12.1+cu126"
VISION = "0.27.1+cu126"
ULTRA = "8.4.254"


def setup():
    """Use only standard library modules until the isolated environment is ready."""
    if os.name != "nt":
        raise RuntimeError("Run this file in VS Code on your Windows laptop with an NVIDIA GPU.")
    if not (3, 11) <= sys.version_info[:2] <= (3, 13) or sys.maxsize <= 2**32:
        raise RuntimeError("Select 64-bit Python 3.12 in VS Code, then run again.")
    BASE.mkdir(parents=True, exist_ok=True)
    print("Working folder:", BASE, flush=True)
    os.environ.pop("PYTHONHOME", None)
    os.environ.pop("PYTHONPATH", None)
    os.environ.update(PYTHONUTF8="1", PYTHONNOUSERSITE="1", MPLBACKEND="Agg")
    if not PYTHON.is_file():
        print("Creating a separate Python environment for this project...", flush=True)
        subprocess.run([sys.executable, "-I", "-m", "venv", str(ENV)], check=True, cwd=BASE)
    os.environ["PATH"] = str(PYTHON.parent) + os.pathsep + os.environ.get("PATH", "")
    os.environ["VIRTUAL_ENV"] = str(ENV)
    ready = ENV / f"ready-{TORCH}-{VISION}-{ULTRA}"
    if ready.exists():
        return
    print("Installing CUDA PyTorch and YOLO. The first setup downloads several GB.", flush=True)
    pip = [str(PYTHON), "-I", "-m", "pip", "--isolated", "install", "--no-cache-dir",
           "--disable-pip-version-check", "--timeout", "180", "--retries", "5"]
    for args in (
        ["--upgrade", "pip"],
        [f"torch=={TORCH}", f"torchvision=={VISION}", "--index-url", CUDA_INDEX],
        [f"ultralytics=={ULTRA}", "opencv-python>=4.10,<5", "PyYAML", "requests", "tqdm",
         "matplotlib", "Pillow"],
    ):
        subprocess.run(pip + args, cwd=BASE, check=True)
    subprocess.run([str(PYTHON), "-I", "-c",
                    "import torch, torchvision, ultralytics, requests, yaml, tqdm, cv2, PIL, matplotlib"],
                   cwd=BASE, check=True)
    ready.touch()


def export_url():
    # Parse the link only. Never execute pasted shell text or write the key to disk.
    text = os.environ.pop("ROBOFLOW_URL", "").strip()
    while True:
        if not text:
            text = getpass("Paste your Roboflow curl command or link (hidden), then press Enter: ").strip()
        found = re.search(r"https://app\.roboflow\.com/ds/[\w-]+\?key=[\w.%-]+", text)
        if found:
            return found.group()
        if re.fullmatch(r"[A-Za-z0-9_-]{8,100}", text):
            return "https://app.roboflow.com/ds/C6ImRB1bUT?key=" + text
        print("Paste the link that contains app.roboflow.com/ds/ and ?key=.")
        text = ""


def download_export(out):
    import requests
    from tqdm import tqdm
    url = export_url()
    part = out.with_suffix(".part")
    for attempt in range(1, 4):
        try:
            with requests.get(url, timeout=(30, 180), stream=True) as response:
                if response.status_code in (400, 401, 403, 404, 410):
                    raise ValueError("Roboflow rejected the link. Get a fresh YOLOv8 link from the same version.")
                response.raise_for_status()
                size = int(response.headers.get("Content-Length", 0)) or None
                with part.open("wb") as fp, tqdm(total=size, unit="B", unit_scale=True, desc="Dataset") as bar:
                    for chunk in response.iter_content(1024 * 1024):
                        fp.write(chunk)
                        bar.update(len(chunk))
            with zipfile.ZipFile(part) as z:
                if "data.yaml" not in z.namelist():
                    raise ValueError("This export has no data.yaml. Use the Roboflow YOLOv8 export.")
            part.replace(out)
            return
        except (requests.RequestException, zipfile.BadZipFile):
            if attempt == 3:
                raise RuntimeError("Download failed three times. Check your connection and get a fresh export link. "
                                   f"You can also save the original ZIP at {out}.") from None
            print("Download interrupted. Retrying...")
            time.sleep(2 * attempt)
        finally:
            part.unlink(missing_ok=True)

def check_gpu():
    import torch, torchvision
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. No training started. Run nvidia-smi and check the NVIDIA driver. "
            "Update your NVIDIA driver, restart Windows, then run this same file again."
        )
    gpu = torch.cuda.get_device_properties(0)
    print(f"GPU: {gpu.name} | VRAM: {gpu.total_memory / 2**30:.1f} GB | "
          f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")
    # Verify an actual GPU calculation and a TorchVision detection operation.
    x = torch.ones((32, 32), device="cuda:0")
    if (x @ x)[0, 0].item() != 32:
        raise RuntimeError("The GPU calculation failed.")
    boxes = torch.tensor([[0., 0., 1., 1.]], device="cuda:0")
    keep = torchvision.ops.nms(boxes, x[0, :1], 0.5)
    if keep.numel() != 1:
        raise RuntimeError("The GPU detection operation failed.")
    print("CUDA test passed. Training and evaluation will use GPU 0.")
    return 0

def as_box(line, n_classes):
    # YOLO detection uses (class_id, x_center, y_center, width, height).
    fields = line.split()
    cid, values = int(fields[0]), list(map(float, fields[1:]))
    if not 0 <= cid < n_classes or not all(0 <= v <= 1 for v in values):
        raise ValueError("Invalid class ID or a coordinate outside [0, 1].")
    polygon = len(values) != 4
    if polygon:
        if len(values) < 6 or len(values) % 2:
            raise ValueError("Expected a bounding box or a polygon with at least three points.")
        xs, ys = values[::2], values[1::2]
        left, right, top, bottom = min(xs), max(xs), min(ys), max(ys)
        values = [(left+right)/2, (top+bottom)/2, right-left, bottom-top]
    if min(values[2:]) <= 0:
        raise ValueError("Box has zero area.")
    return cid, values, polygon

def prepare_export(archive, work):
    import yaml
    from tqdm import tqdm
    root = work
    counts, examples, report = {}, {}, {}
    with zipfile.ZipFile(archive) as z:
        metadata = [yaml.safe_load(z.read(f)) for f in z.infolist() if f.filename == "data.yaml"]
        if not metadata or any(m != metadata[0] for m in metadata):
            raise ValueError("Expected a YOLOv8 export with consistent data.yaml entries.")
        names = metadata[0]["names"]
        if isinstance(names, dict):
            names = [v for _, v in sorted(names.items(), key=lambda kv: int(kv[0]))]
        names = [str(n) for n in names]  # Keep Roboflow's original ID order.
        if len(names) != int(metadata[0]["nc"]):
            raise ValueError("Class count and names disagree.")
        for split in ("train", "valid", "test"):
            images, labels = root/split/"images", root/split/"labels"
            images.mkdir(parents=True)
            labels.mkdir()
            items = [f for f in z.infolist() if re.fullmatch(split + r"/images/[^/]+\.(?:jpe?g|png)", f.filename, re.I)]
            if not items or len({Path(f.filename).stem for f in items}) != len(items):
                raise ValueError(f"Missing images or duplicate image IDs in {split}.")
            counts[split] = Counter()
            converted = 0
            for index, info in enumerate(tqdm(items, desc=split)):
                image = images / f"{index:06d}{Path(info.filename).suffix.lower()}"
                label = labels / (image.stem + ".txt")
                source = f"{split}/labels/{Path(info.filename).stem}.txt"
                lines = z.read(source).decode("utf-8-sig").splitlines()
                rows = []
                for number, line in enumerate(lines, 1):
                    if not line.strip():
                        continue
                    try:
                        cls, box, polygon = as_box(line, len(names))
                    except ValueError as e:
                        raise ValueError(f"{source}, line {number} — {e}") from e
                    rows.append(" ".join(map(str, [cls, *box])))
                    converted += int(polygon)
                    counts[split][cls] += 1
                    if split == "train" and (cls not in examples or min(box[2:]) > min(examples[cls][1][2:])):
                        examples[cls] = (image, box)
                image.write_bytes(z.read(info))
                label.write_text("\n".join(rows), encoding="utf-8")
            report[split] = (len(items), sum(counts[split].values()), converted)
            print(f"{split} — {len(items):,} images, {sum(counts[split].values()):,} boxes, {converted:,} converted polygons")
    config = dict(path=str(DATASET), train="train/images", val="valid/images", test="test/images",
                  nc=len(names), names=names)
    data = work / "data.yaml"
    data.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    with (work / "classes.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(["id", "export_name", "train_boxes", "validation_boxes", "test_boxes"])
        for i, name in enumerate(names):
            writer.writerow([i, name, *[counts[s][i] for s in ("train", "valid", "test")]])
    return root, data, names, examples, report


def class_preview(NAMES, EXAMPLES, output):
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from math import ceil

    rows = ceil(len(NAMES) / 5)
    fig, axes = plt.subplots(rows, 5, figsize=(13, 2.4 * rows), squeeze=False)
    for i, ax in enumerate(axes.flat):
        ax.axis("off")
        if i >= len(NAMES):
            continue
        ax.set_title(f"ID {i}  ·  {NAMES[i]}", fontsize=10)
        if i not in EXAMPLES:
            ax.text(0.2, 0.5, "No training box")
            continue
        path, (cx, cy, w, h) = EXAMPLES[i]
        with Image.open(path) as im:
            W, H = im.size
            crop = im.crop(((cx-w/2)*W, (cy-h/2)*H, (cx+w/2)*W, (cy+h/2)*H))
            ax.imshow(crop.convert("RGB"))
    plt.tight_layout()
    fig.savefig(output, dpi=100)
    plt.close(fig)


def get_data():
    """Publish a new dataset only after every image and annotation has been processed."""
    import yaml
    marker = DATASET / "ready.json"
    if marker.exists():
        info = json.loads(marker.read_text(encoding="utf-8"))
        for split in ("train", "valid", "test"):
            count = info["report"][split][0]
            for folder in ("images", "labels"):
                if sum(1 for f in (DATASET / split / folder).glob("[0-9]*.*") if f.is_file()) != count:
                    raise RuntimeError(f"Missing data in {split}. Rename {DATASET} and rerun to rebuild.")
        path = DATASET / "data.yaml"
        if yaml.safe_load(path.read_text(encoding="utf-8"))["names"] != info["names"]:
            raise ValueError("Class names changed. Check dataset/data.yaml before continuing.")
        print("Reusing prepared dataset", DATASET)
        return path, info["archive_id"]

    if DATASET.exists():
        raise RuntimeError(f"Unrecognized folder. Move {DATASET} aside and run again.")
    archive = ARCHIVE
    if not archive.exists() and (SCRIPT.parent / "roboflow.zip").is_file():
        archive = SCRIPT.parent / "roboflow.zip"
    if not archive.exists():
        download_export(archive)
    if not zipfile.is_zipfile(archive):
        raise ValueError(f"Invalid ZIP. Rename {archive} and rerun for a new download.")
    with archive.open("rb") as fp:
        digest = hashlib.file_digest(fp, "sha256").hexdigest()
    tmp = Path(tempfile.mkdtemp(dir=BASE, prefix="preparing_"))
    try:
        _, _, names, examples, report = prepare_export(archive, tmp)
        class_preview(names, examples, tmp / "class_preview.jpg")
        (tmp / "ready.json").write_text(
            json.dumps(dict(archive_id=digest, report=report, names=names), indent=2), encoding="utf-8")
        tmp.rename(DATASET)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
    print("Class preview", DATASET / "class_preview.jpg")
    return DATASET / "data.yaml", digest

def train(data, archive_id, cfg, device):
    from ultralytics import YOLO
    run = RUNS / cfg["run_name"]
    run.mkdir(parents=True, exist_ok=True)
    last = run / "weights" / "last.pt"
    best = run / "weights" / "best.pt"
    source = run / "dataset_id.txt"
    if source.exists() and source.read_text().strip() != archive_id:
        raise ValueError("This run used another dataset. Change RUN_NAME at the top of train.py.")
    if not source.exists() and (last.exists() or best.exists()):
        raise ValueError("This folder already has unknown weights. Change RUN_NAME.")
    source.write_text(archive_id)
    opts = dict(data=str(data), device=device, workers=cfg["workers"], batch=cfg["batch"],
                imgsz=cfg["imgsz"], cache=False)
    if last.is_file():
        model = YOLO(str(last))
        if model.ckpt.get("epoch", -1) < 0:
            print("Training previously finished. Reusing the best weights.")
        elif model.ckpt.get("optimizer") is not None:
            print("Resuming from", last)
            model.train(resume=True, **opts)
        else:
            raise RuntimeError("Checkpoint is missing optimizer state. Change RUN_NAME.")
    elif best.exists():
        raise RuntimeError("Found best.pt without last.pt. Change RUN_NAME to keep the old model.")
    else:
        model = YOLO("yolo11n.pt")
        model.train(**opts, epochs=cfg["epochs"], patience=cfg["patience"],
                    project=str(RUNS), name=cfg["run_name"], exist_ok=True,
                    seed=42, val=True, plots=True, save=True, amp=True)
    if not best.is_file():
        raise FileNotFoundError(f"Expected trained model at {best}. Check the training output.")
    print("Best model", best)
    return best

def evaluate(best, data, cfg, device):
    from ultralytics import YOLO
    run = best.parent.parent
    report = run / "test_metrics.json"
    if report.is_file() and report.stat().st_mtime >= best.stat().st_mtime:
        scores = json.loads(report.read_text())
    else:
        m = YOLO(str(best)).val(data=str(data), split="test", imgsz=cfg["imgsz"],
                batch=cfg["batch"], device=device, workers=cfg["workers"], project=str(run),
                name="test", exist_ok=True, plots=True)
        scores = {"precision": float(m.box.mp), "recall": float(m.box.mr),
                  "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map)}
        report.write_text(json.dumps(scores, indent=2))
    shutil.copyfile(data.parent / "classes.csv", run / "classes.csv")
    for name, value in scores.items():
        print(f"{name:12} {value:.4f}")
    return scores

def predict(best, cfg, device, photo=None):
    from ultralytics import YOLO
    source = Path(photo) if photo else next((DATASET / "valid" / "images").iterdir())
    if not source.is_file():
        raise FileNotFoundError(source)
    result = YOLO(str(best)).predict(str(source), imgsz=cfg["imgsz"], conf=cfg["confidence"],
                                    device=device, verbose=False)[0]
    output = best.parent.parent / "prediction.jpg"
    result.save(filename=str(output))
    print(f"Detected {len(result.boxes)} objects. Prediction saved to {output}")
    return output


def run_training(batch, workers):
    import gc
    import torch
    os.chdir(BASE)
    device = check_gpu()
    cfg = dict(epochs=EPOCHS, imgsz=IMAGE_SIZE, batch=batch, workers=workers,
               run_name=RUN_NAME, patience=8, confidence=0.25)
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", RUN_NAME):
        raise ValueError("RUN_NAME should contain only letters, digits, underscores and hyphens.")
    data, archive_id = get_data()
    print(f"Training YOLO11n on GPU {device} | {EPOCHS} epochs | batch {batch} | {IMAGE_SIZE}px")
    best = train(data, archive_id, cfg, device)
    dest = BASE / "best.pt" if RUN_NAME == "fruit_veg" else BASE / f"{RUN_NAME}_best.pt"
    temp = dest.with_suffix(".pt.tmp")
    shutil.copyfile(best, temp)
    temp.replace(dest)
    print("Trained weights saved:", dest)
    gc.collect()
    torch.cuda.empty_cache()
    evaluate(best, data, cfg, device)
    predict(best, cfg, device)
    print("\nFINISHED\nModel:", dest, "\nResults:", best.parent.parent)


def launch():
    """Use a fresh process after an out-of-memory error to release all CUDA allocations."""
    setup()
    batch, workers = BATCH, 2
    while True:
        result = subprocess.run(
            [str(PYTHON), "-I", "-X", "utf8", "-u", str(SCRIPT), "--train", str(batch), str(workers)],
            cwd=BASE)
        if result.returncode == 0:
            return
        if result.returncode == 71 and batch > 1:
            batch = max(1, batch // 2)
            print(f"GPU memory was full. Retrying with batch {batch}.", flush=True)
        elif result.returncode == 72 and workers:
            workers = 0
            print("Retrying with data loading in the main process.", flush=True)
        else:
            raise SystemExit(result.returncode)


def entry():
    if len(sys.argv) == 4 and sys.argv[1] == "--train":
        try:
            run_training(int(sys.argv[2]), int(sys.argv[3]))
        except RuntimeError as exc:
            msg = str(exc).lower()
            if "out of memory" in msg and ("cuda" in msg or "gpu" in msg):
                print("CUDA ran out of memory. Close other GPU applications if this persists.")
                raise SystemExit(71)
            if "dataloader worker" in msg or "paging file is too small" in msg:
                print("Windows could not start a data loader worker.", exc)
                raise SystemExit(72)
            raise
    else:
        launch()


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    try:
        entry()
    except KeyboardInterrupt:
        raise SystemExit("Stopped. Rerun this file to continue after the last saved epoch.")
    except subprocess.CalledProcessError:
        raise SystemExit("Setup failed. Read the package error above. Check internet and disk space, then rerun.")
    except EOFError:
        raise SystemExit("Use VS Code's Run Python File in Terminal button so you can paste the download link.")
    except zipfile.BadZipFile:
        raise SystemExit("The ZIP is damaged. Move roboflow.zip aside and rerun to download it again.")
    except (OSError, ImportError, RuntimeError, ValueError, KeyError) as exc:
        raise SystemExit(f"Training stopped. {exc}")
