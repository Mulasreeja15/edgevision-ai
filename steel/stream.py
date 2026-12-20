"""Local video inspection and validation-only operating point selection."""

import argparse, json, time
from pathlib import Path
import cv2, numpy as np, onnxruntime as ort

ROOT = Path(__file__).resolve().parent
names = (
    json.loads((ROOT / "data/classes.json").read_text())
    if (ROOT / "data/classes.json").exists()
    else [
        "crazing",
        "inclusion",
        "patches",
        "pitted_surface",
        "rolled-in_scale",
        "scratches",
    ]
)


class Detector:
    def __init__(self):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.net = ort.InferenceSession(
            str(ROOT.parent / "runtime/detector.onnx"),
            opts,
            providers=["CPUExecutionProvider"],
        )

    def predict(self, image, flip=False, threshold=0.05):
        h, w = image.shape[:2]
        d = min(h, w)
        y, x = (h - d) // 2, (w - d) // 2
        im = cv2.resize(image[y : y + d, x : x + d], (160, 160))
        candidates = []
        for rev in range(1 + int(flip)):
            frame = cv2.flip(im, 1) if rev else im
            blob = cv2.dnn.blobFromImage(frame, 1 / 255, swapRB=True)
            rows = self.net.run(None, {self.net.get_inputs()[0].name: blob})[0][0].T
            for row in rows[rows[:, 4:].max(axis=1) >= threshold]:
                cx, cy, bw, bh = map(float, row[:4])
                if rev:
                    cx = 160 - cx
                k = int(row[4:].argmax())
                candidates.append(
                    (
                        k,
                        float(row[4 + k]),
                        [(cx - bw / 2) / 160, (cy - bh / 2) / 160, bw / 160, bh / 160],
                    )
                )
        keep = []
        for k in range(len(names)):
            group = [r for r in candidates if r[0] == k]
            if group:
                ids = cv2.dnn.NMSBoxes(
                    [r[2] for r in group], [r[1] for r in group], threshold, 0.45
                )
                keep.extend(group[i] for i in ids)
        return sorted(keep, key=lambda r: -r[1])


def iou(a, b):
    x, y, w, h = a
    u, v, s, t = b
    inter = max(0, min(x + w, u + s) - max(x, u)) * max(
        0, min(y + h, v + t) - max(y, v)
    )
    return inter / (w * h + s * t - inter or 1)


def score(records, t):
    tp = pred = total = 0
    for boxes, truth in records:
        remaining = truth.copy()
        total += len(truth)
        for k, conf, box in boxes:
            if conf < t:
                continue
            pred += 1
            overlap, j = max(
                ((iou(box, b), j) for j, (c, b) in enumerate(remaining) if c == k),
                default=(0, -1),
            )
            if overlap >= 0.5:
                tp += 1
                remaining.pop(j)
    if not total:
        raise ValueError("No annotations")
    return dict(
        threshold=t,
        tp=tp,
        fp=pred - tp,
        fn=total - tp,
        precision=round(tp / max(pred, 1), 4),
        recall=round(tp / total, 4),
        f1=round(2 * tp / (pred + total), 4),
    )


def collect(net, split, flip):
    records = []
    for p in sorted((ROOT / "data/images" / split).glob("*.jpg")):
        truth = []
        for line in (
            (ROOT / "data/labels" / split / (p.stem + ".txt")).read_text().splitlines()
        ):
            k, x, y, w, h = map(float, line.split())
            truth.append((int(k), [x - w / 2, y - h / 2, w, h]))
        records.append((net.predict(cv2.imread(str(p)), flip), truth))
    if len(records) != 270:
        raise ValueError("Expected full split")
    return records


def benchmark(net):
    trials = []
    for flip in (False, True):
        val = collect(net, "val", flip)
        for t in range(5, 81, 5):
            trials.append(dict(flip=flip, **score(val, t / 100)))
    best = max(trials, key=lambda r: r["f1"])
    test = collect(net, "test", False)
    chosen = collect(net, "test", True) if best["flip"] else test
    result = dict(
        selected=best,
        baseline_test=score(test, 0.25),
        selected_test=score(chosen, best["threshold"]),
        validation=trials,
    )
    print(list(result.values())[:3])
    (ROOT / "operating.json").write_text(json.dumps(result, indent=2))


def inspect(net, source, dest, limit):
    config = {"flip": False, "threshold": 0.25}
    cap = cv2.VideoCapture(0 if source == "camera" else source)
    out = None
    history = []
    try:
        while len(history) < limit:
            ok, im = cap.read()
            if not ok:
                break
            h, w = im.shape[:2]
            d = min(h, w)
            crop = im[(h - d) // 2 : (h + d) // 2, (w - d) // 2 : (w + d) // 2].copy()
            if out is None:
                out = cv2.VideoWriter(
                    dest + ".mp4",
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    cap.get(cv2.CAP_PROP_FPS) or 25,
                    (d, d),
                )
                if not out.isOpened():
                    raise RuntimeError("Video encoder unavailable")
            start = time.perf_counter()
            boxes = net.predict(crop, config["flip"], config["threshold"])
            elapsed = (time.perf_counter() - start) * 1000
            history.append(
                dict(
                    frame=len(history),
                    ms=round(elapsed, 3),
                    boxes=[dict(label=names[k], score=s, xywh=b) for k, s, b in boxes],
                )
            )
            for k, s, b in boxes:
                x, y, bw, bh = [int(i * d) for i in b]
                cv2.rectangle(crop, (x, y), (x + bw, y + bh), (60, 230, 140), 2)
                cv2.putText(
                    crop,
                    f"{names[k]} {s:.2f}",
                    (max(0, x), max(16, y)),
                    0,
                    0.43,
                    (20, 170, 250),
                    1,
                )
            out.write(crop)
    finally:
        cap.release()
        if out:
            out.release()
    if not history:
        raise ValueError("No video frames")
    latency = np.percentile([r["ms"] for r in history], [50, 95]).tolist()
    Path(dest + ".json").write_text(
        json.dumps(dict(p50_p95_ms=latency, frames=history))
    )
    print(len(history), latency)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="benchmark, camera or a video path")
    parser.add_argument("--output", default="inspection")
    parser.add_argument("--frames", type=int, default=300)
    args = parser.parse_args()
    net = Detector()
    if args.source == "benchmark":
        benchmark(net)
    else:
        inspect(net, args.source, args.output, args.frames)
