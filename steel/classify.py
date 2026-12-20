"""Train a compact convolutional-stem ViT and benchmark CPU inference."""

import torch, cv2, numpy as np, json, time
from torch import nn
from pathlib import Path
import onnxruntime as ort

torch.manual_seed(42)
torch.set_num_threads(2)
names = json.loads(Path("data/classes.json").read_text())


def load(split):
    files = sorted(Path("data/images", split).glob("*.jpg"))
    x = np.stack(
        [
            cv2.resize(cv2.imread(str(f), 0), (64, 64), interpolation=cv2.INTER_AREA)
            for f in files
        ]
    )
    return (
        torch.tensor(x[:, None], dtype=torch.float32) / 255,
        torch.tensor([names.index(f.stem.rsplit("_", 1)[0]) for f in files]),
        files,
    )


class SteelViT(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for a, b in [(1, 16), (16, 32), (32, 64)]:
            layers.extend([nn.Conv2d(a, b, 3, 2, 1), nn.BatchNorm2d(b), nn.GELU()])
        self.stem = nn.Sequential(*layers)
        self.positions = nn.Parameter(torch.randn(1, 64, 64) * 0.02)
        self.blocks = nn.Sequential(
            *[
                nn.TransformerEncoderLayer(
                    64, 4, 128, 0.1, batch_first=True, norm_first=True
                )
                for _ in range(2)
            ]
        )
        self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 6))

    def forward(self, x):
        f = self.stem(
            (x - x.mean((2, 3), keepdim=True)) / (x.std((2, 3), keepdim=True) + 0.01)
        )
        tokens = f.flatten(2).transpose(1, 2) + self.positions
        return self.head(self.blocks(tokens).mean(1))


def gradcam(net, x):
    cache = []
    hook = net.stem.register_forward_hook(lambda m, i, o: cache.append(o))
    logits = net(x)
    hook.remove()
    act = cache[0]
    grad = torch.autograd.grad(logits.max(), act)[0]
    heat = (act * grad.mean((2, 3), keepdim=True)).sum(1).relu()[0].detach().numpy()
    return cv2.resize(heat / (heat.max() + 1e-9), (200, 200))


def drift(base, batch):
    # Population Stability Index on raw per-frame brightness, with smoothing.
    edges = np.r_[
        -np.inf,
        np.unique(np.quantile(base.mean((1, 2, 3)).numpy(), np.arange(0.1, 1, 0.1))),
        np.inf,
    ]

    def dist(a):
        n = np.histogram(a.mean((1, 2, 3)).numpy(), edges)[0] + 0.5
        return n / n.sum()

    a, b = dist(base), dist(batch)
    return float(((a - b) * np.log(a / b)).sum())


def train():
    x, y, _ = load("train")
    v, w, _ = load("val")
    net = SteelViT()
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    best = -1
    for epoch in range(16):
        net.train()
        for ids in torch.randperm(len(x)).split(48):
            a = x[ids]
            if torch.rand(()) < 0.5:
                a = a.flip(3)
            logits = net(a)
            loss = nn.functional.cross_entropy(logits, y[ids], label_smoothing=0.04)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            score = (net(v).argmax(1) == w).float().mean().item()
        print(epoch, score, flush=True)
        if score > best:
            best = score
            torch.save(net.state_dict(), "best.pt")
    net.load_state_dict(torch.load("best.pt", weights_only=True))
    t, l, files = load("test")
    torch.backends.mha.set_fastpath_enabled(False)
    with torch.no_grad():
        z = net(t)
    cm = np.zeros((6, 6), int)
    np.add.at(cm, (l.numpy(), z.argmax(1).numpy()), 1)
    torch.onnx.export(
        net,
        t[:1],
        "steel.onnx",
        opset_version=17,
        input_names=["image"],
        output_names=["logits"],
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession("steel.onnx", opts, providers=["CPUExecutionProvider"])

    def run(a):
        return sess.run(None, {"image": a.numpy()})[0]

    for _ in range(10):
        run(t[:1])
    ms = []
    pred = []
    for a in t.split(1):
        start = time.perf_counter()
        pred.append(run(a))
        ms.append((time.perf_counter() - start) * 1000)
    err = float(np.max(np.abs(np.vstack(pred) - z.numpy())))
    print("error", err, flush=True)
    assert np.allclose(np.vstack(pred), z.numpy(), atol=0.001)
    demo = {}
    for label in range(6):
        idx = next(
            (j for j in range(len(l)) if l[j] == label and z[j].argmax() == label), None
        )
        if idx is None:
            continue
        heat = gradcam(net, t[idx : idx + 1])
        demo[names[label]] = files[idx].name
        cv2.imwrite(
            names[label] + ".png",
            cv2.applyColorMap((255 * heat).astype("uint8"), cv2.COLORMAP_INFERNO),
        )
    metrics = dict(
        classes=names,
        confusion=cm.tolist(),
        correct=int(cm.trace()),
        tested=len(l),
        val_accuracy=best,
        onnx_ms_p50=float(np.median(ms)),
        onnx_ms_p95=float(np.percentile(ms, 95)),
        max_logit_error=err,
        baseline_psi=drift(x, t),
        brighter_psi=drift(x, (t + 0.15).clip(0, 1)),
        cam_examples=demo,
    )
    Path("classification.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    train()
