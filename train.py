import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import json
import re
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "ml-100k"
URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"


def load():
    if not (DATA / "u.item").exists() or not (DATA / "u.data").exists():
        filename, _ = urlretrieve(URL)
        with ZipFile(filename) as archive:
            for name in ("u.data", "u.item"):
                archive.extract("ml-100k/" + name, DATA.parent)
        Path(filename).unlink()
    ratings = np.loadtxt(DATA / "u.data", dtype=int)
    rows = (DATA / "u.item").read_text(encoding="latin1").splitlines()
    return ratings, rows


def split(events):
    order = np.lexsort((events[:, 1], events[:, 3], events[:, 0]))
    groups = np.split(order, np.cumsum(np.bincount(events[:, 0])[1:-1]))
    test = np.zeros(len(events), dtype=bool)
    for indices in groups:
        test[indices[int(len(indices) * .8):]] = True
    return events[~test], events[test]


def matrix(events, shape):
    x = np.zeros(shape, dtype=np.int8)
    x[events[:, 0] - 1, events[:, 1] - 1] = events[:, 2]
    return x


def fit(x):
    likes = (x >= 4).astype(float)
    features = TruncatedSVD(n_components=50, random_state=42).fit_transform(likes.T)
    return dict(popular=likes.sum(axis=0).astype(int),
                knn=cosine_similarity(likes.T).round(5),
                svd=cosine_similarity(features).round(5))


def evaluate(train, test):
    models = fit(train)
    weights = 1 / np.log2(np.arange(2, 12))
    results = {key: [] for key in models}
    for history, future in zip(train, test):
        liked, relevant = history >= 4, future >= 4
        if not liked.any() or not relevant.any():
            continue
        candidates = np.flatnonzero(history == 0)
        for key, model in models.items():
            scores = model if model.ndim == 1 else model[liked].mean(axis=0)
            top = candidates[np.argsort(-scores[candidates], kind="stable")[:10]]
            hits = relevant[top]
            ndcg = hits @ weights / weights[:relevant.sum()].sum()
            results[key].append([hits.mean(), hits.sum() / relevant.sum(), ndcg])
    return dict(users=len(results["popular"]), train=int(np.count_nonzero(train)),
                test=int(np.count_nonzero(test)), metrics=["Precision@10","Recall@10","NDCG@10"],
                scores={k: np.mean(v, axis=0).round(6).tolist() for k,v in results.items()})


def catalog(rows, x):
    genres = "Прочее Боевик Приключения Мультфильм Детский Комедия Криминал Документальный Драма Фэнтези Нуар Ужасы Мюзикл Детектив Мелодрама Фантастика Триллер Военный Вестерн".split()
    movies = []
    for row in rows:
        fields = row.split("|")
        i = int(fields[0])
        title = fields[1].strip()
        match = re.search(r"\((\d{4})\)$", title)
        year = int(match[1]) if match else 0
        if match:
            title = title[:match.start()].strip()
        title = re.sub(r"^(.+), (The|A|An)$", r"\2 \1", title)
        values = x[:, i - 1]
        movies.append(dict(id=i, title=title, year=year,
                           genres=[g for g,f in zip(genres, fields[5:]) if f=="1"],
                           rating=round(float(values[values>0].mean()),2),
                           count=int(np.count_nonzero(values))))
    return movies


def main():
    events, rows = load()
    shape = (events[:,0].max(), len(rows))
    train, test = [matrix(part, shape) for part in split(events)]
    assert not (train * test).any()
    report = json.dumps(evaluate(train, test), indent=2)
    print(report, flush=True)
    (ROOT / "metrics.json").write_text(report)
    full = matrix(events, shape)
    with (ROOT / "data.js").open("w", encoding="utf8") as out:
        out.write("const movies=" + json.dumps(catalog(rows, full), ensure_ascii=False))
        out.write(";\nconst models={")
        for key, model in fit(full).items():
            out.write(key + ":")
            json.dump(model.tolist(), out, separators=(",",":"))
            out.write(",\n")
        out.write("};\n")


if __name__ == "__main__":
    main()
