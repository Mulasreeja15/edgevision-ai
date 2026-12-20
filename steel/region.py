"""Train a compact two-stage detector on the same steel images."""

import random
from pathlib import Path
import torch
from torchvision.io import read_image, ImageReadMode
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn as create
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_convert


def sample(file, augment=False):
    image = read_image(str(file), ImageReadMode.RGB).float() / 255
    labels = Path("data/labels") / file.parent.name / (file.stem + ".txt")
    rows = torch.tensor(
        [[float(x) for x in line.split()] for line in labels.read_text().splitlines()]
    ).reshape(-1, 5)
    if augment:
        for axis in (1, 2):
            if random.random() < 0.5:
                image = image.flip(3 - axis)
                rows[:, axis] = 1 - rows[:, axis]
    boxes = box_convert(rows[:, 1:], "cxcywh", "xyxy").clamp(0, 1) * image.shape[-1]
    return image, dict(boxes=boxes, labels=rows[:, 0].long() + 1)


def network(pretrain=False):
    model = create(weights=None, weights_backbone=None, min_size=160, max_size=160)
    if pretrain:
        state = torch.hub.load_state_dict_from_url(
            "https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth",
            check_hash=True,
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(state, strict=False)
    model.roi_heads.box_predictor = FastRCNNPredictor(
        model.roi_heads.box_predictor.cls_score.in_features, 7
    )
    return model


if __name__ == "__main__":
    torch.manual_seed(42)
    random.seed(42)
    model = network(True)
    model.backbone.body.requires_grad_(False)
    model.train()
    model.backbone.body.eval()
    opt = torch.optim.SGD(
        [p for p in model.parameters() if p.requires_grad],
        lr=0.005,
        momentum=0.9,
        weight_decay=0.0005,
    )
    files = sorted(Path("data/images/train").glob("*.jpg"))
    assert len(files) == 1259
    for epoch in range(3):
        random.shuffle(files)
        for i in range(0, len(files), 16):
            images, targets = zip(*(sample(p, True) for p in files[i : i + 16]))
            opt.zero_grad()
            loss = sum(model(list(images), list(targets)).values())
            if not torch.isfinite(loss):
                raise ValueError(loss)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            if i % 320 == 0:
                print(epoch, i, loss.item(), flush=True)
        torch.save(model.state_dict(), "region.pt")
