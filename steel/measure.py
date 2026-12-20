"""Shared evaluation for YOLO and Faster R-CNN. Run each model in a new process."""

import argparse, json, os, resource, time
from pathlib import Path
import numpy as np
import torch
from torchvision.ops import box_iou
from region import network, sample

os.environ["YOLO_OFFLINE"] = "true"
from ultralytics import YOLO
from ultralytics.utils.ops import non_max_suppression


def metrics(records):
    # 101-point interpolated average precision on the same class-aware matching rule
    per_class = []
    for label in range(1, 7):
        matched = []
        total = 0
        for truth, pred in records:
            gt = truth["boxes"][truth["labels"] == label]
            total += len(gt)
            mask = pred["labels"] == label
            boxes = pred["boxes"][mask]
            if not len(boxes):
                continue
            overlaps = box_iou(boxes, gt).numpy()
            for scores, score in zip(overlaps, pred["scores"][mask].tolist()):
                ok = bool(len(scores) and scores.max() >= 0.5)
                if ok:
                    overlaps[:, scores.argmax()] = -1
                matched.append((score, ok))
        if not total:
            raise ValueError("Missing class in split")
        tp = np.cumsum([v for _, v in sorted(matched, key=lambda pair: -pair[0])])
        p = tp / np.arange(1, len(tp) + 1)
        ap = np.mean(
            [p[tp / total >= r].max(initial=0) for r in np.linspace(0, 1, 101)]
        )
        per_class.append(float(ap))
    return dict(
        map50=round(float(np.mean(per_class)), 5), ap50=[round(v, 5) for v in per_class]
    )


def load(mode, size):
    if mode == "region":
        net = network()
        net.load_state_dict(
            torch.load("region.pt", map_location="cpu", weights_only=True)
        )
        net.roi_heads.score_thresh = 0.001
        net.roi_heads.nms_thresh = 0.7
        net.transform.min_size = (size,)
        net.transform.max_size = size
        net.eval()

        def predict(im):
            return net([im])[0]
    else:
        path = (
            "runs/transfer/weights/best.pt"
            if mode == "reference"
            else f"runs/pilot_{mode}/weights/last.pt"
        )
        net = YOLO(path).model.float().eval()

        def predict(im):
            batch = torch.nn.functional.interpolate(
                im.unsqueeze(0), size=(size, size), mode="bilinear", align_corners=False
            )
            out = non_max_suppression(
                net(batch)[0], conf_thres=0.001, iou_thres=0.7, max_det=100
            )[0]
            return dict(
                boxes=out[:, :4].clamp(0, size) * im.shape[-1] / size,
                scores=out[:, 4],
                labels=out[:, 5].long() + 1,
            )

    return predict, sum(p.numel() for p in net.parameters())


@torch.inference_mode()
def measure(mode, size, split):
    torch.set_num_threads(1)
    predict, params = load(mode, size)
    paths = sorted(Path("data/images", split).glob("*.jpg"))
    assert len(paths) == 270
    im, _ = sample(paths[0])
    for _ in range(10):
        predict(im)
    records = []
    times = []
    for path in paths:
        im, truth = sample(path)
        start = time.perf_counter()
        pred = predict(im)
        times.append((time.perf_counter() - start) * 1000)
        records.append((truth, pred))
    result = dict(
        model=mode,
        size=size,
        split=split,
        images=len(paths),
        params=params,
        **metrics(records),
        median_ms=round(float(np.median(times)), 2),
        p95_ms=round(float(np.percentile(times, 95)), 2),
        peak_process_mib=round(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1
        ),
    )
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "mode", choices=["region", "small", "plain", "nano", "reference"]
    )
    parser.add_argument("size", type=int, choices=[128, 160, 192, 224])
    parser.add_argument("split", choices=["val", "test"])
    args = parser.parse_args()
    measure(args.mode, args.size, args.split)
