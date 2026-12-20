"""Transfer YOLO11n to NEU-DET. Select with validation data only."""

import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen

os.environ["YOLO_OFFLINE"] = "true"
from ultralytics import YOLO

URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
SHA = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"


def train():
    weights = Path("yolo11n.pt")
    if not weights.exists():
        weights.write_bytes(urlopen(URL, timeout=120).read())
    if hashlib.sha256(weights.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected pretrained checkpoint")
    net = YOLO(str(weights))
    net.train(
        data="data/steel.yaml",
        epochs=9,
        imgsz=160,
        device="cpu",
        batch=32,
        optimizer="AdamW",
        lr0=0.001,
        warmup_epochs=1,
        workers=0,
        cache="ram",
        seed=42,
        project=str(Path("runs").resolve()),
        name="transfer",
        mosaic=0.4,
        close_mosaic=3,
        flipud=0.5,
        fliplr=0.5,
        hsv_s=0,
        hsv_h=0,
        plots=False,
        amp=False,
        verbose=False,
    )
    best = YOLO(str(net.trainer.best))
    result = best.val(
        data="data/steel.yaml",
        split="test",
        imgsz=160,
        batch=32,
        device="cpu",
        workers=0,
        plots=False,
        verbose=False,
    )
    scores = {
        "metrics": result.results_dict,
        "ap50": {
            best.names[int(k)]: float(a)
            for k, a in zip(result.box.ap_class_index, result.box.ap50)
        },
    }
    Path("transfer.json").write_text(json.dumps(scores, indent=2))


if __name__ == "__main__":
    train()
