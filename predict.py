"""Local CPU inference. Run python predict.py clip.mp4 or python predict.py photo.jpg."""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path
import sys
import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent
SIZE = 640


class Detector:
    def __init__(self, folder=ROOT / "models"):
        self.names = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))["names"]
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.net = ort.InferenceSession(str(folder / "best.onnx"), sess_options=opts,
                                        providers=["CPUExecutionProvider"])
        self.key = self.net.get_inputs()[0].name

    def detect(self, frame, conf):
        h, w = frame.shape[:2]
        ratio = SIZE / max(w, h)
        dw, dh = max(1, round(w * ratio)), max(1, round(h * ratio))
        left, top = (SIZE - dw) // 2, (SIZE - dh) // 2
        pad = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
        pad[top:top+dh, left:left+dw] = cv2.resize(frame, (dw, dh))
        rgb = np.ascontiguousarray(pad[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        rows = self.net.run(None, {self.key: rgb})[0][0].T
        if rows.shape[1] != len(self.names) + 4:
            raise ValueError("Model outputs and class list do not match.")
        ids = rows[:, 4:].argmax(axis=1)
        scores = rows[:, 4:].max(axis=1)
        keep = scores >= conf
        if not keep.any():
            return []
        scores, ids = scores[keep], ids[keep]
        x, y, bw, bh = rows[keep, :4].T
        x1 = np.clip((x-bw/2-left) * w/dw, 0, w-1)
        x2 = np.clip((x+bw/2-left) * w/dw, 0, w-1)
        y1 = np.clip((y-bh/2-top) * h/dh, 0, h-1)
        y2 = np.clip((y+bh/2-top) * h/dh, 0, h-1)
        boxes = np.column_stack((x1, y1, x2-x1, y2-y1))
        out = []
        for label in np.unique(ids):
            group = np.where((ids == label) & (x2 > x1) & (y2 > y1))[0]
            if not len(group):
                continue
            chosen = cv2.dnn.NMSBoxes(boxes[group].tolist(), scores[group].tolist(), 0.0, 0.7)
            for index in np.asarray(chosen).flatten():
                i = group[index]
                out.append((int(label), float(scores[i]), int(x1[i]), int(y1[i]), int(x2[i]), int(y2[i])))
        return sorted(out, key=lambda row: -row[1])[:300]

    def draw(self, frame, results):
        scale = max(0.43, min(1.2, max(frame.shape[:2])/1450))
        for cid, score, x1, y1, x2, y2 in reversed(results):
            color = [(61, 110, 6), (184, 94, 27), (34, 73, 155), (145, 51, 100)][cid % 4]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, max(2, round(scale*3)))
            name = f"{self.names[cid]} {score:.0%}"
            (width, height), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            ty = max(y1, height+9)
            tx = max(0, min(x1, frame.shape[1]-width-9))
            cv2.rectangle(frame, (tx, ty-height-9), (tx+width+8, ty), color, -1)
            cv2.putText(frame, name, (tx+4, ty-5), cv2.FONT_HERSHEY_SIMPLEX, scale, (255,255,255), 1, cv2.LINE_AA)
        return frame


def run(path, options):
    detector = Detector()
    out = options.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    is_image = path.suffix.lower() in (".jpg", ".jpeg", ".webp", ".png", ".bmp")
    stem = path.stem + "_detected"
    target = out / (stem + (".jpg" if is_image else ".mp4"))
    table = out / (stem + ".csv")
    if not options.replace and (target.exists() or table.exists()):
        raise FileExistsError(f"Results already exist. Choose a different --out folder or use --replace. {target}")
    cap = writer = None
    n = 0
    try:
        if is_image:
            frame = cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
            fps, total = 1.0, 1
        else:
            cap = cv2.VideoCapture(str(path))
            ok, frame = cap.read()
            fps = cap.get(cv2.CAP_PROP_FPS)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if not math.isfinite(fps) or not 0 < fps <= 300:
                fps = 25.0
            if ok:
                h,w=frame.shape[:2]
                writer = cv2.VideoWriter(str(target),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
                if not writer.isOpened():
                    raise RuntimeError("MP4 encoder unavailable. Use Save video in OPEN.html.")
        if frame is None:
            raise ValueError("Could not decode this file. Try JPG, PNG, H.264 MP4 or WebM.")
        with table.open("w",newline="",encoding="utf-8") as f:
            csvout=csv.writer(f)
            csvout.writerow(["frame","seconds","count","class_id","export_label","confidence","left_px","top_px","right_px","bottom_px"])
            while frame is not None:
                detections=detector.detect(frame,options.conf)
                base=[n,round(n/fps,4),len(detections)]
                if not detections:
                    csvout.writerow(base+[""]*7)
                for cid,score,*xyxy in detections:
                    csvout.writerow(base+[cid,detector.names[cid],round(score,6),*xyxy])
                annotated=detector.draw(frame,detections)
                n+=1
                if is_image:
                    ok, encoded = cv2.imencode(".jpg",annotated)
                    if not ok: raise RuntimeError("Could not encode image.")
                    encoded.tofile(target)
                    break
                writer.write(annotated)
                if n%25==0: print(f"Processed {n} / {total or '?'} frames",flush=True)
                ok,frame=cap.read()
                if not ok: break
    finally:
        if writer is not None: writer.release()
        if cap is not None: cap.release()
    if total > n + 1:
        print(f"Warning: read {n} of the reported {total} frames. Check the clip for decoding issues.")
    print(f"Finished {n} frames.\n{target}\n{table}")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path,help="Local photo or video file")
    parser.add_argument("--conf",type=float,default=.25,help="Threshold from 0.05 to 0.95")
    parser.add_argument("--out",type=Path,default=ROOT/"output",help="Folder for the result and CSV")
    parser.add_argument("--replace",action="store_true",help="Replace previous output for this name")
    args=parser.parse_args()
    if not .05 <= args.conf <= .95: parser.error("Use --conf between 0.05 and 0.95.")
    if not args.input.is_file(): parser.error("Choose an existing local image or video file.")
    run(args.input.resolve(), args)

if __name__ == "__main__":
    try: main()
    except (OSError,RuntimeError,ValueError,cv2.error) as exc:
        sys.exit(f"Processing stopped. {exc}")
