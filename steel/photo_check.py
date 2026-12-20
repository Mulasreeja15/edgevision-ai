"""External examples are qualitative only. No ground-truth boxes are available."""

from pathlib import Path
import json
import torch
from torchvision.io import read_image, ImageReadMode
from measure import load


@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    names = json.loads(Path("data/classes.json").read_text())
    report = {}
    for model in ["reference", "nano", "small", "plain"]:
        predict, _ = load(model, 160)
        report[model] = {}
        for source in ["scratch", "brush"]:
            im = (
                read_image("../docs/" + source + ".jpg", ImageReadMode.RGB).float()
                / 255
            )
            pred = predict(im)
            rows = []
            for b, s, k in zip(pred["boxes"], pred["scores"], pred["labels"]):
                if float(s) >= 0.25:
                    rows.append(
                        dict(
                            label=names[int(k) - 1],
                            score=round(float(s), 4),
                            xyxy=b.round().int().tolist(),
                        )
                    )
            report[model][source] = rows
    Path("photo_check.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
