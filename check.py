import train
import numpy as np
import json

events, rows = train.load()
shape = (943, 1682)
a, b = train.split(events)
assert len(events) == 100000 and len(rows) == shape[1]
assert np.count_nonzero(train.matrix(events, shape)) == len(events)
first = np.full(944, np.iinfo(int).max)
np.minimum.at(first, b[:, 0], b[:, 3])
assert np.all(a[:, 3] <= first[a[:, 0]])
ties = a[:, 3] == first[a[:, 0]]
print("Users with tied timestamps:", len(np.unique(a[ties, 0])))
assert train.evaluate(train.matrix(a, shape), train.matrix(b, shape)) == json.loads(
    (train.ROOT / "metrics.json").read_text())
strict = train.evaluate(train.matrix(a[~ties], shape),
                        train.matrix(np.vstack([b, a[ties]]), shape))
print("Strict timestamp split:", strict)
