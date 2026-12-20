"""Controlled CPU transfer trials. Final epochs only, no test-set selection."""

from pathlib import Path
import hashlib, os, sys
from urllib.request import urlopen

os.environ["YOLO_OFFLINE"] = "true"
from ultralytics import YOLO
from transfer import SHA


def train(mode):
    name = "yolo11s" if mode == "small" else "yolo11n"
    weights = Path(name + ".pt")
    if not weights.exists():
        weights.write_bytes(
            urlopen(
                "https://github.com/ultralytics/assets/releases/download/v8.3.0/"
                + weights.name,
                timeout=120,
            ).read()
        )
    digest = (
        "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"
        if mode == "small"
        else SHA
    )
    if hashlib.sha256(weights.read_bytes()).hexdigest() != digest:
        raise ValueError("Unexpected checkpoint")
    options = dict(mosaic=0.4, flipud=0.5, fliplr=0.5)
    if mode == "plain":
        options = dict(mosaic=0, flipud=0, fliplr=0, translate=0, scale=0, hsv_v=0)
    YOLO(str(weights)).train(
        data="data/steel.yaml",
        epochs=3,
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
        name="pilot_" + mode,
        close_mosaic=1,
        hsv_s=0,
        hsv_h=0,
        plots=False,
        amp=False,
        verbose=False,
        **options,
    )


if __name__ == "__main__":
    for mode in sys.argv[1:] or ["nano", "plain", "small"]:
        if mode not in ("nano", "plain", "small"):
            raise ValueError(mode)
        train(mode)
