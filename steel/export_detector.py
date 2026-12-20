"""Export a trained YOLO checkpoint for local use and check numerical parity."""

from pathlib import Path
import argparse
import os
import json
import shutil

os.environ["YOLO_OFFLINE"] = "true"
import torch
from ultralytics import YOLO
import numpy as np
import onnxruntime as ort


def export(weights):
    detector = YOLO(str(weights))
    labels = json.loads(Path("data/classes.json").read_text())
    assert list(detector.names.values()) == labels
    path = detector.export(
        format="onnx", imgsz=160, opset=17, dynamic=False, simplify=False, device="cpu"
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    runtime = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    net = detector.model.float().eval()
    imgs = torch.rand(1, 3, 160, 160, generator=torch.Generator().manual_seed(42))
    with torch.no_grad():
        pred = net(imgs)
    if isinstance(pred, tuple):
        pred = pred[0]
    actual = runtime.run(None, {runtime.get_inputs()[0].name: imgs.numpy()})[0]
    assert actual.shape == (1, 10, 525)
    np.testing.assert_allclose(pred.numpy(), actual, rtol=0.001, atol=0.001)
    target = Path("../runtime/detector.onnx")
    target.parent.mkdir(exist_ok=True)
    shutil.copyfile(path, target)
    print("Verified", actual.shape, "and saved", target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    export(parser.parse_args().checkpoint)
