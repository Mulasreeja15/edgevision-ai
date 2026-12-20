"""Train YOLO from the bundled architecture without downloading checkpoints."""

import os

os.environ["YOLO_OFFLINE"] = "true"
from ultralytics import YOLO
from pathlib import Path
import json

if __name__ == "__main__":
    model = YOLO("yolo11n.yaml")
    model.train(
        data="data/steel.yaml",
        device="cpu",
        epochs=6,
        imgsz=96,
        batch=32,
        workers=0,
        project=str(Path("runs").resolve()),
        name="steel",
        seed=42,
        pretrained=False,
        plots=False,
        optimizer="AdamW",
        lr0=0.002,
        close_mosaic=2,
        save=True,
        amp=False,
    )
    result = YOLO(str(model.trainer.best)).val(
        data="data/steel.yaml",
        split="test",
        imgsz=96,
        batch=32,
        device="cpu",
        workers=0,
        plots=False,
    )
    Path("detection.json").write_text(json.dumps(result.results_dict, indent=2))
