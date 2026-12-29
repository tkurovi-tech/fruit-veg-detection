# Harvest · Fruit and vegetable detection

**Extract the ZIP, then open `OPEN.html` in Chrome or Edge.** This is the video-enabled version. The model and CPU runtime are inside the HTML file. You can run this file on its own. Media stays in the browser.

## Classroom demonstration

1. Wait for **CPU ready**. Open a clear photo or drag it onto the preview.
2. Pick **Open video** and select an H.264 MP4 or VP8 WebM file. The first prediction starts playback. Pause, replay or drag the timeline. For fast motion, try 0.5× or 0.25×.
3. Show the same paused frame at 25% and 70% confidence. The higher threshold filters out more detections. It can hide real objects too. Toggle **Labels** for crowded scenes.
4. Select **Save frame** to keep a PNG, **Save CSV** to export sampled results, or **Save video** to record an annotated WebM. The recording starts at the beginning and runs at normal playback speed. Keep this tab in front until the browser downloads the file. Use **Stop & save** for a shorter clip. The output is silent.
5. **Camera** runs live detection after browser permission. Use **Stop camera** to release it. A saved video works even on laptops where camera access is blocked.
6. Open **Model report** to discuss the held-out test results. Test on new examples before the presentation and keep a short local clip available.

### What the display means

- The browser runs one ONNX model call at a time, at most five times per second. On slower CPUs it analyzes fewer frames. The displayed boxes can lag a moving object. Pause to analyze a specific frame. The Python route below processes every decoded frame.
- Each count describes a single frame. There is no tracking or deduplication of objects across time. CPU timing measures the model call and depends on the laptop.
- The original labels are `1` through `29` plus `anyio`. They are in Roboflow's exported order. Class ID 1 maps to the label `10`. The project has no verified mapping from those names to actual types of produce.
- The browser CSV contains sample number, source time, threshold at inference, count, class ID, label, confidence and normalized corner coordinates. Seeking or replay can revisit a timestamp. Blank class fields indicate a frame with zero detections. The last 25,000 samples are kept. Starting a video recording starts a fresh log. Save the CSV before opening another file.
- The preview limits video frames to a 1,280-pixel longest side. The model sees a 640 × 640 letterboxed image. Class-specific non-maximum suppression uses IoU 0.70. At most 300 boxes are shown per frame. Crowded images can exceed this limit.

## Training and evaluation

The supplied checkpoint was trained for 30 epochs using YOLO11n, batch size 8 and a 640-pixel input. GPU training took about 97 minutes. Training and validation included box labels and polygon outlines converted to tight axis-aligned boxes. The dataset split was preserved.

| Split | Images | Labeled objects |
| --- | ---: | ---: |
| Training | 11,019 | 116,624 |
| Validation | 3,146 | 32,723 |
| Test | 1,568 | 16,080 |
| Total | 15,733 | 165,427 |

| Held-out test metric | Result |
| --- | ---: |
| Precision | 66.47% |
| Recall | 66.76% |
| mAP50 | 67.64% |
| mAP50–95 | 41.64% |

These are the original test results from the training run. They do not measure video tracking, frame rate or accuracy on a new clip. Class imbalance is substantial. For example, label `3` has only two test annotations in one image. High scores on small classes can be unstable. The 300-detection limit should also be considered for very dense scenes.

## Included files

| File or folder | Role |
| --- | --- |
| `OPEN.html` | Standalone offline detector for photos, recorded video and live camera |
| `models/best.pt` | Original trained PyTorch checkpoint |
| `models/best.onnx` | Exact exported ONNX model extracted from the supplied demo |
| `models/metadata.json` | Ordered class names and original test scores |
| `models/manifest.json` | Model file digests and class count |
| `original/FruitVeg_Demo.html` | Unchanged first version with photos and camera snapshots |
| `web/` | Editable page template, CSS, browser controls and detection worker |
| `vendor/` | ONNX Runtime Web 1.22.0 files, MIT license and dependency notices |
| `train.py` | Original Windows CUDA training and validation pipeline |
| `make_demo.py` | Original PyTorch to ONNX export and first-version HTML generator |
| `build.py`, `BUILD_ON_WINDOWS.cmd` | Build the current video app and ZIP |
| `predict.py`, `requirements.txt` | Optional Python inference on the CPU |
| `results/` | Log-derived epoch metrics, test scores, per-class results and label order |
| `docs/` | Optional training notebook and presentation notes |
| `tests/` | Offline integrity checks and a browser test checklist |

## Optional Python CPU inference

If a clip cannot play in the browser, or if you need predictions for every frame, open PowerShell in the extracted FruitVeg folder. Use 64-bit Python 3.12. Installation needs an internet connection once. All subsequent inference runs use the bundled ONNX model locally.

```powershell
py -3.12 -m venv .cpu
.\.cpu\Scripts\python.exe -m pip install -r requirements.txt
.\.cpu\Scripts\python.exe predict.py "C:\Videos\fruit.mp4"
.\.cpu\Scripts\python.exe predict.py "C:\Photos\fruit.jpg" --conf 0.4
```

The default output folder is `output`. Change it with `--out`. The tool refuses to replace prior results unless you pass `--replace`. Video output is silent MPEG-4 Part 2 in an MP4 container. Open it in a compatible media player. It uses the decoded source resolution and nominal frame rate. Variable-rate footage may change timing. The CSV uses zero-based frame indices and pixel coordinates. This path may be slower than real time.

## Rebuild without retraining

Edit `web/template.html`, `web/styles.css`, `web/app.js` or `web/detector.js`. Open the generated HTML to test changes. The raw template uses build placeholders.

On Windows, double-click `BUILD_ON_WINDOWS.cmd`, or run the following from the project root with Python 3.11 or newer.

```powershell
python build.py --from "." --out "dist" --both
python tests/verify.py
```

This uses the original HTML for the exported weights and the original checkpoint for the ZIP. It writes `dist/FruitVeg_Video.html` and `dist/FruitVeg_Complete.zip`. The project ZIP contains the rebuilt HTML named `OPEN.html`. Existing outputs with those names in `dist` will be replaced. The builder reads data blocks from the original HTML without running its scripts. If only an ONNX file is available, point `--from` to a separate folder containing `best.onnx` and `metadata.json` and omit `--both`.

## Optional retraining on the original NVIDIA laptop

The trained model is already included. No training is needed for the classroom demo.

1. Run `train.py` with 64-bit Python 3.12 on Windows and a compatible NVIDIA driver. It creates its own environment in `%USERPROFILE%\FruitVeg\.venv` and downloads the CUDA packages. The script resumes an interrupted run or reuses completed weights. For a new run, use a separate project directory by changing `BASE` in the script. Keep the default run name if using the original exporter.
2. Supply your authorized Roboflow YOLOv8 export via the hidden prompt, or place `roboflow.zip` beside the script. The 15,733 original images, local environment and access key are excluded from this ZIP.
3. After **FINISHED**, run `make_demo.py` on the training laptop while the environment is available. It uses the default FruitVeg folder under your user profile. If you changed the training directory, update `ROOT` in the exporter to match. This exports a trusted checkpoint to ONNX and creates the original image demo. The exporter may need internet to obtain ONNX and runtime files.
4. Generate the video edition with `python build.py --from "$HOME\FruitVeg" --out "dist" --both`. Point the source at the chosen training folder. The files under `results` document the supplied run. Replace those summaries if distributing a different run.

An optional Colab notebook is included for reference. It is independent of the local browser app.

## Troubleshooting

- **The app shows only images.** Open the top-level `OPEN.html`. The archived HTML inside `original` is intentionally unchanged.
- **An attachment preview appears.** Download the ZIP and extract it first. Open the file in a desktop browser, outside the messaging app.
- **No boxes.** Pause on a well-lit frame and lower the threshold gradually. Check the Boxes toggle. An empty result can be correct.
- **Video cannot be decoded.** A filename extension does not guarantee codec support. Try a standard H.264 MP4 or VP8 WebM clip, or use the optional Python route.
- **The picture stutters.** Slow playback, close other heavy programs, or process the clip with Python in advance. Long browser recordings use memory. Prefer short clips for the live demonstration.

The browser UI uses local code and ONNX Runtime Web. The model export retains Ultralytics license metadata. See [Ultralytics](https://github.com/ultralytics/ultralytics), [ONNX Runtime](https://github.com/microsoft/onnxruntime) and the included notices for software details.
