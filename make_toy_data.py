"""Synthetic inputs in the cluster layout, for a smoke test:  python make_toy_data.py DIR"""
import sys
from pathlib import Path

import numpy as np

import config as C

rng = np.random.default_rng(0)
out = Path(sys.argv[1] if len(sys.argv) > 1 else "toy")
out.mkdir(parents=True, exist_ok=True)
DIM, NA = 32, 4000
D = len(C.DISCIPLINES)
field_dir = rng.normal(size=(D, DIM))
papers, works = [], []
pid = 1000
for a in range(1, NA + 1):
    fy = 1988 + (a * 28) // (NA + 1)          # ids ordered by cohort
    home = 0 if rng.random() < 0.6 else int(rng.integers(1, D))
    pos = field_dir[home] + rng.normal(scale=0.5, size=DIM)
    mover = rng.random() < 0.2
    target = int(rng.integers(0, D))
    rate = rng.uniform(0.8, 3.0)
    if rng.random() < 0.05:                       # earlier work outside papers.tsv
        works.append((pid, 1985, [a], []))
        pid += 1
    for y in range(fy, C.YEAR_MAX + 1):
        if mover and y > fy + 6:
            pos = pos + 0.15 * (field_dir[target] - pos)
        pos = pos + rng.normal(scale=0.05, size=DIM)
        for _ in range(rng.poisson(rate) if y > fy else 1):
            v = pos + rng.normal(scale=0.4, size=DIM)
            sims = field_dir @ v
            tags = sorted({int(sims.argmax())} | ({int(np.argsort(sims)[-2])} if rng.random() < 0.3 else set()))
            co = [int(x) for x in rng.integers(max(1, a - 300), a + 1, size=rng.integers(0, 3))
                  if 0 < x < a]                    # older co-authors only
            papers.append((pid, y, [a] + co, [C.DISCIPLINES[t] for t in tags], v))
            works.append((pid, y, [a] + co, []))
            pid += 1
# citations: each work cites a few earlier papers
ids = np.array([p[0] for p in papers])
yrs = np.array([p[1] for p in papers])
works2 = []
for w in works:
    earlier = ids[yrs < w[1]]
    refs = list(rng.choice(earlier, size=min(len(earlier), 5), replace=False)) if len(earlier) else []
    works2.append((w[0], w[1], w[2], [int(r) for r in refs]))

with open(out / "papers.tsv", "w") as fh:
    fh.write("paper_id\tyear\tauthor_ids\tfields\n")
    for p in papers:
        fh.write(f"{p[0]}\t{p[1]}\t{';'.join(map(str, sorted(set(p[2]))))}\t{';'.join(p[3])}\n")
with open(out / "works.tsv", "w") as fh:
    fh.write("\t".join(f"c{i}" for i in range(24)) + "\n")
    for w in works2:
        cols = [""] * 24
        cols[0], cols[2], cols[3] = str(w[0]), "article", str(w[1])
        cols[11] = "[" + ",".join(map(str, w[2])) + "]"
        cols[23] = "[" + ",".join(map(str, w[3])) + "]"
        fh.write("\t".join(cols) + "\n")
E = np.stack([p[4] for p in papers]).astype("float16")
order = rng.permutation(len(papers))                 # ids not sorted, as on the cluster
np.save(out / "embeddings_needed.npy", E[order])
np.save(out / "embeddings_needed_ids.npy", ids[order])
cited = np.zeros(len(ids), dtype=np.int64)
pos = {p: i for i, p in enumerate(ids)}
for w in works2:
    for r in w[3]:
        cited[pos[r]] += 1
np.savez(out / "paper_cites.npz", ids=ids, cited_by=cited)
print(f"{len(papers):,} papers, {len(works2):,} works, {NA:,} authors -> {out}")
