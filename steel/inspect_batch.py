"""Score a directory of cropped steel images, reporting input drift separately."""

from pathlib import Path
import argparse, json
import numpy as np
import cv2
import onnxruntime as ort


def inspect(folder):
    profile = json.loads(Path("profile.json").read_text())
    model = ort.InferenceSession("compact.onnx", providers=["CPUExecutionProvider"])
    rows = []
    for file in sorted(folder.iterdir()):
        if file.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp"):
            continue
        a = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
        if a is None:
            raise ValueError("Unreadable image " + file.name)
        tile = (
            cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
            / 255
        )
        logits = model.run(None, {"image": tile[None, None]})[0][0]
        rows.append(
            dict(
                file=file.name,
                label=profile["classes"][int(logits.argmax())],
                brightness=float(tile.mean()),
            )
        )
    if not rows:
        raise ValueError("No supported images")
    bins = [-np.inf] + profile["edges"] + [np.inf]
    n = np.histogram([r["brightness"] for r in rows], bins)[0] + 0.5
    p = n / n.sum()
    base = np.array(profile["proportions"])
    psi = float(((p - base) * np.log(p / base)).sum())
    return dict(count=len(rows), brightness_psi=psi, images=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print(json.dumps(inspect(parser.parse_args().folder), indent=2))
