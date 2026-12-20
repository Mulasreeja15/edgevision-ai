from classify import load, names, np, json, Path

x, _, _ = load("train")
values = x.mean((1, 2, 3)).numpy()
edges = np.unique(np.quantile(values, np.arange(0.1, 1, 0.1)))
n = np.histogram(values, np.r_[-np.inf, edges, np.inf])[0] + 0.5
Path("profile.json").write_text(
    json.dumps(
        dict(classes=names, edges=edges.tolist(), proportions=(n / n.sum()).tolist()),
        indent=2,
    )
)
