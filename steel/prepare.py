"""Convert NEU-DET Pascal VOC labels into a reproducible YOLO split."""

import collections, hashlib, json, random, sys, zipfile
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2, numpy as np

out = Path("data").resolve()


def prepare(archive):
    z = zipfile.ZipFile(archive)
    paths = {
        Path(k).stem: k
        for k in z.namelist()
        if k.split("/")[-2] in ("IMAGES", "Validation_Images") and k.endswith(".jpg")
    }
    labels = {
        Path(k).stem: k
        for k in z.namelist()
        if k.endswith(".xml")
        and k.split("/")[-2] in ("ANNOTATIONS", "Validation_Annotations")
    }
    names = sorted({k.rsplit("_", 1)[0] for k in paths})
    print(len(paths), len(labels), names)
    assert len(names) == 6
    groups = collections.defaultdict(list)
    seen = set()
    for key in sorted(paths.keys() & labels.keys()):
        arr = cv2.imdecode(np.frombuffer(z.read(paths[key]), np.uint8), 0)
        digest = hashlib.sha256(arr.tobytes()).digest()
        if digest in seen:
            continue
        seen.add(digest)
        items = []
        for obj in ET.fromstring(z.read(labels[key])).findall("object"):
            box = obj.find("bndbox")
            x, y, X, Y = [
                max(0, min(200, int(box.findtext(k)))) / 200
                for k in ("xmin", "ymin", "xmax", "ymax")
            ]
            if X > x and Y > y:
                items.append(
                    f"{names.index(obj.findtext('name'))} {(x + X) / 2} {(y + Y) / 2} {X - x} {Y - y}"
                )
        if items:
            groups[key.rsplit("_", 1)[0]].append((key, items))
    rng = random.Random(42)
    for label in names:
        rows = groups[label]
        rng.shuffle(rows)
        for i, (key, items) in enumerate(rows):
            split = "test" if i < 45 else "val" if i < 90 else "train"
            for folder in ["images", "labels"]:
                (out / folder / split).mkdir(exist_ok=True, parents=True)
            (out / "images" / split / (key + ".jpg")).write_bytes(z.read(paths[key]))
            (out / "labels" / split / (key + ".txt")).write_text("\n".join(items))
    (out / "steel.yaml").write_text(
        f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\nnames: "
        + json.dumps(names)
    )
    (out / "classes.json").write_text(json.dumps(names))
    print(
        {
            k: len(list((out / "images" / k).glob("*.jpg")))
            for k in ["train", "val", "test"]
        }
    )


if __name__ == "__main__":
    prepare(sys.argv[1])
