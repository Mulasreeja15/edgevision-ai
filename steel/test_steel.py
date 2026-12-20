from inspect_batch import inspect, Path, json

d = inspect(Path("data/images/test"))
metrics = json.loads(Path("classification.json").read_text())
assert d["count"] == metrics["tested"]
hits = sum(row["file"].rsplit("_", 1)[0] == row["label"] for row in d["images"])
assert hits == json.loads(Path("benchmark.json").read_text())["compact.onnx"]["correct"]
assert abs(d["brightness_psi"] - metrics["baseline_psi"]) < 0.01
assert metrics["brighter_psi"] > metrics["baseline_psi"]
print(hits, d["count"], d["brightness_psi"])
