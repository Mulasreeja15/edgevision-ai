"""Quantize transformer projections and compare both ONNX variants on CPU."""

from classify import load, ort, np, Path, time, json
from onnxruntime.quantization import quantize_dynamic, QuantType

quantize_dynamic(
    "steel.onnx",
    "compact.onnx",
    op_types_to_quantize=["MatMul", "Gemm"],
    weight_type=QuantType.QInt8,
)
x, y, _ = load("test")
summary = {}
for path in ["steel.onnx", "compact.onnx"]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    net = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])

    def infer(a):
        return net.run(None, {"image": a})[0]

    arr = x.numpy()
    for _ in range(20):
        infer(arr[:1])
    times = []
    pred = []
    for tile in arr:
        start = time.perf_counter_ns()
        logits = infer(tile[None])
        times.append((time.perf_counter_ns() - start) / 1e6)
        pred.append(logits.argmax())
    summary[path] = dict(
        bytes=Path(path).stat().st_size,
        correct=int((np.array(pred) == y.numpy()).sum()),
        p50_ms=float(np.median(times)),
        p95_ms=float(np.percentile(times, 95)),
    )
print(summary)
Path("benchmark.json").write_text(json.dumps(summary, indent=2))
