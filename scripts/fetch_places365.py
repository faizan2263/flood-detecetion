"""
Fetch only the needed Places365 classes (normal rivers, lakes, dams, roads, ...) as non-flood images.

    .venv/bin/python -I scripts/fetch_places365.py

Source: HF dataset ljnlonoljpiljm/places365-256px (Places365-standard train, 256 px, sorted by class).
The full dataset is 24.7 GB. This script reads each parquet footer, uses the row-group label statistics
to find where each class lives, and downloads only those row groups (HTTP range reads).
Images go to datasets/raw/places365_subset/<class>/<shard>_<row>.jpg. Licence: research / non-commercial.
"""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

REPO = "ljnlonoljpiljm/places365-256px"
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "datasets" / "raw" / "places365_subset"
WATER = ["river", "creek", "canal/natural", "canal/urban", "lake/natural", "pond", "dam", "bridge",
         "harbor", "boathouse", "waterfall", "coast"]
ROADS = ["street", "highway", "alley", "crosswalk", "residential neighborhood", "village", "valley",
         "bazaar/outdoor"]
CAP = {**{c: 1000 for c in WATER}, **{c: 400 for c in ROADS}}


def main():
    fs = HfFileSystem()
    files = sorted(s.rfilename for s in HfApi().dataset_info(REPO).siblings if s.rfilename.endswith(".parquet"))
    names = None
    where = {c: [] for c in CAP}  # class -> [(file, row_group)]
    for f in files:
        pf = pq.ParquetFile(fs.open(f"datasets/{REPO}/{f}"))
        if names is None:
            names = json.loads(pf.schema_arrow.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
            idx = {n: i for i, n in enumerate(names)}
            want = {idx[c]: c for c in CAP}
            col = [pf.metadata.schema.column(i).path for i in range(pf.metadata.num_columns)].index("label")
        for g in range(pf.metadata.num_row_groups):
            st = pf.metadata.row_group(g).column(col).statistics
            for lab in range(st.min, st.max + 1):
                if lab in want:
                    where[want[lab]].append((f, g))
    print({c: len(v) for c, v in where.items()}, "row groups per class")

    opened = {}
    for c, groups in where.items():
        d = OUT / c.replace("/", "_").replace(" ", "_")
        d.mkdir(parents=True, exist_ok=True)
        have = len(list(d.glob("*.jpg")))
        if have >= CAP[c]:
            print(f"{c}: already {have}")
            continue
        # spread the picks over the whole class instead of taking the first images
        order = [groups[i] for i in np.linspace(0, len(groups) - 1, len(groups)).astype(int)]
        order = order[::2] + order[1::2]
        n = 0
        lab_id = names.index(c)
        for f, g in order:
            if n >= CAP[c]:
                break
            pf = opened.get(f) or opened.setdefault(f, pq.ParquetFile(fs.open(f"datasets/{REPO}/{f}")))
            t = pf.read_row_group(g)
            labels = t.column("label").to_pylist()
            imgs = t.column("image").to_pylist()
            rows = [r for r, lab in enumerate(labels) if lab == lab_id]
            step = max(1, len(rows) // 50)   # at most ~50 per row group, spread out
            for r in rows[::step]:
                if n >= CAP[c]:
                    break
                (d / f"{Path(f).stem.split('-')[1]}_{g:04d}_{r:03d}.jpg").write_bytes(imgs[r]["bytes"])
                n += 1
        print(f"{c}: {n} images", flush=True)


if __name__ == "__main__":
    main()
