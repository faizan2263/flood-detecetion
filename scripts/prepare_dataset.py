"""
SAGE / FloodSafe - build one combined flood / non-flood dataset from every source.

    .venv/bin/python -I scripts/prepare_dataset.py            # full run
    .venv/bin/python -I scripts/prepare_dataset.py --limit 300  # quick test (300 per source)

Steps
 1. Read every source straight from its zip / parquet / folder (nothing is unpacked in full).
 2. Map each source's labels to  flood / non_flood.
 3. Clean: drop unreadable files, unsupported formats (svg, gif), tiny images (<100 px),
    extreme aspect ratios (banners) and flat graphics/clip-art (very few colours).
 4. Resize so the longest side is at most 512 px and save as JPEG in data/processed/<label>/.
 5. Remove exact duplicates (same file bytes) and near duplicates (perceptual hash, also
    mirrored copies). If copies of the same picture carry different labels, all copies
    are dropped and listed in data/review/label_conflicts.csv.
 6. Group similar-looking images, so that a group never spans train / val / test (no leakage).
 7. Group-aware split, stratified by label and source: 70 / 15 / 15.
    DisasterClassification keeps its own split, because the reference SigLIP models were
    trained on its train split; their baseline must not be measured on those images.
 8. Write data/catalog.csv (every candidate, with drop reason), data/splits.csv (kept images)
    and data/prep_report.json, then verify that every path in splits.csv exists and opens.
"""
import argparse
import csv
import hashlib
import io
import json
import multiprocessing as mp
import random
import re
import shutil
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
DS = ROOT / "datasets"
OUT = ROOT / "data"
PROC = OUT / "processed"
REVIEW = OUT / "review"

MAX_SIDE = 512
MIN_SIDE = 100
MAX_ASPECT = 3.0
MIN_COLOURS = 64          # unique colours in a 64x64 thumbnail; photos have far more
NEAR_DUP = 4              # pHash Hamming distance <= this  -> same picture
GROUP_DIST = 8            # pHash distance <= this          -> keep in the same split
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42
RASTER = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
Image.MAX_IMAGE_PIXELS = 250_000_000

# source priority (lower = preferred copy when duplicates are found)
SOURCES = ["s0_floodimg", "s1_roadway", "s2_flood10k", "s3_disastercls", "s4_intel", "s5_places",
           "s6_atlantis", "s7_euflood", "s8_riwa", "s9_weather",
           "s10_floodimgds", "s11_fixedcam", "s12_cdd", "s13_disaster4", "s14_medic", "s15_crisismmd"]
WEAK_FLOOD_MIN = 0.7      # weakly labelled flood images (label = "from a flood event") need CLIP flood score >= this
TRUSTED = {"s7_euflood"}      # labels by hydrologists: win label conflicts with copies in other sources
ATLANTIS_FLOOD_ID = 17        # ATLANTIS masks are 1-based indexes into aquanet/dataloader/info.json "label"
ATLANTIS_FLOOD_FRAC = 0.02    # at least this share of flood pixels -> flood image
ATLANTIS_SKIP = {"marsh", "wetland", "mangrove"}   # standing water that looks like flooding
# CLIP-based checks (need data/clip_scores.csv from scripts/clip_audit.py)
SOCIAL = {"s2_flood10k", "s3_disastercls"}   # social-media sources: many screenshots/memes
NONPHOTO_DROP = {True: 0.5, False: 0.8}      # non-photo prob. cut-off: social sources / curated photo sources
NONPHOTO_EXEMPT = {"s9_weather"}  # CLIP calls hail/lightning photos "weather radar maps"; checked by eye: photos
SUSPECT_FLOOD = 0.10      # flood-labelled photo whose CLIP flood score is below this -> held for review
SUSPECT_NONFLOOD = 0.95   # non-flood photo whose CLIP flood score is above this -> held for review
SCENE_COS = 0.95          # CLIP cosine similarity at or above which two images count as the same scene
SOURCE_INFO = {
    "s0_floodimg": "FloodIMG / hhrclemson flooding-image-dataset (datasets/archive.zip) - flood only",
    "s1_roadway": "Roadway flooding (Sazara et al. 2019, datasets/archive(1).zip) - flood only",
    "s2_flood10k": "Flood10k (Mendeley 4sgcd7zdsp v1) - flooded / normal",
    "s3_disastercls": "TheNetherWatcher/DisasterClassification (HF parquet) - flooded / non-flooded",
    "s4_intel": "Intel image classification (Kaggle) - non-flood scenes",
    "s5_places": "Places365 subset (normal rivers, lakes, dams, bridges, roads, villages) - non-flood",
    "s6_atlantis": "ATLANTIS waterbody images (Erfani et al. 2022) - flood if >=2% flood pixels in mask, else non-flood",
    "s7_euflood": "European Flood 2013 (Barz et al. 2018, Wikimedia) - hydrologist relevance: flooding / irrelevant",
    "s8_riwa": "RIWA river water segmentation (Kaggle franzwagner) - normal rivers, non-flood",
    "s9_weather": "Weather image recognition (Kaggle jehanbhathena, CC0) - 11 weather types, non-flood",
    "s10_floodimgds": "Flood images for disaster detection (Kaggle kabeer2004) - flood",
    "s11_fixedcam": "Fixed river-channel cameras SESC2/SHOP/SHOP2 (Kaggle shrimantasatpati/flooded) - water inside "
                    "the channel in all inspected frames -> non-flood (hard negatives resembling the deployment camera)",
    "s12_cdd": "Comprehensive Disaster Dataset (Kaggle varpit94) - Water_Disaster -> flood",
    "s13_disaster4": "Cyclone/Wildfire/Flood/Earthquake dataset (Kaggle alex1994) - flood class only",
    "s14_medic": "MEDIC (Zenodo 6625120): Mouzannar 'flood' folder (labelled) + AIDR flood events (weak, CLIP-confirmed)",
    "s15_crisismmd": "CrisisMMD (HF QCRI/CrisisMMD) Sri Lanka floods + Hurricane Harvey, informative images "
                     "(weak, CLIP-confirmed)",
}


# --------------------------------------------------------------------------- sources
def items_zip(source, zpath, rule, limit):
    """rule(member_name) -> (label, subclass) or None to skip."""
    out = []
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            name = info.filename
            if info.is_dir() or "__MACOSX" in name or Path(name).name.startswith("."):
                continue
            r = rule(name)
            if r is None:
                continue
            label, sub = r
            out.append(dict(source=source, orig=name, label=label, subclass=sub,
                            orig_split="", kind="zip", container=str(zpath)))
    return limit_items(out, limit)


def limit_items(items, limit):
    if limit:
        random.Random(SEED).shuffle(items)
        items = items[:limit]
    return items


def collect(limit):
    items = []
    # s0 FloodIMG: every image under "Flood Images/" is a flood photo
    items += items_zip("s0_floodimg", DS / "archive.zip",
                       lambda n: ("flood", "") if n.startswith("Flood Images/") else None, limit)
    # s1 roadway: Dataset/images are flooded roads (Dataset/labels are masks, not photos)
    items += items_zip("s1_roadway", DS / "archive(1).zip",
                       lambda n: ("flood", "road") if n.startswith("Dataset/images/") else None, limit)

    # s2 Flood10k
    def f10k(n):
        if n.startswith("Flood10k/flooded/"):
            return "flood", ""
        if n.startswith("Flood10k/normal/"):
            return "non_flood", ""
        return None
    items += items_zip("s2_flood10k", DS / "Flood10k.zip", f10k, limit)

    # s3 DisasterClassification parquet: 0 = flooded, 1 = non-flooded
    pdir = DS / "raw" / "hf__TheNetherWatcher__DisasterClassification" / "data"
    dc = []
    for split_name, f in (("train", "train"), ("val", "validation"), ("test", "test")):
        pf = pdir / f"{f}-00000-of-00001.parquet"
        t = pq.read_table(pf)
        for i, (img, lab) in enumerate(zip(t.column("image").to_pylist(), t.column("label").to_pylist())):
            dc.append(dict(source="s3_disastercls", orig=f"{f}/{i:05d}",
                           label="flood" if lab == 0 else "non_flood", subclass="",
                           orig_split=split_name, kind="parquet", container=str(pf), data=img["bytes"]))
    items += limit_items(dc, limit)

    # s4 Intel: seg_train + seg_test, all six scene classes are non-flood (seg_pred is unlabelled)
    ib = DS / "raw" / "puneet6060__intel-image-classification"
    intel = []
    for part in ("seg_train/seg_train", "seg_test/seg_test"):
        for p in sorted((ib / part).glob("*/*")):
            if p.suffix.lower() in RASTER:
                intel.append(dict(source="s4_intel", orig=str(p.relative_to(ib)), label="non_flood",
                                  subclass=p.parent.name, orig_split="", kind="file", container=str(p)))
    items += limit_items(intel, limit)

    # s5 Places365 subset (scripts/fetch_places365.py): normal scenes, all non-flood
    pb = DS / "raw" / "places365_subset"
    places = [dict(source="s5_places", orig=str(p.relative_to(pb)), label="non_flood", subclass=p.parent.name,
                   orig_split="", kind="file", container=str(p))
              for p in sorted(pb.glob("*/*.jpg"))]
    items += limit_items(places, limit)

    # s6 ATLANTIS: label from the segmentation mask (flood pixels), not from the search folder
    ab = DS / "raw" / "atlantis" / "atlantis"
    atl = []
    for p in sorted(ab.glob("images/*/*/*")):
        split_, folder = p.parent.parent.name, p.parent.name
        if folder in ATLANTIS_SKIP or p.suffix.lower() not in RASTER:
            continue
        m = ab / "masks" / split_ / folder / (p.stem + ".png")
        if not m.exists():
            continue
        frac = float((np.asarray(Image.open(m)) == ATLANTIS_FLOOD_ID).mean())
        if frac >= ATLANTIS_FLOOD_FRAC:
            lab = "flood"
        elif folder == "flood":
            continue          # searched as "flood" but (almost) no flood pixels: ambiguous, skip
        else:
            lab = "non_flood"
        atl.append(dict(source="s6_atlantis", orig=str(p.relative_to(ab)), label=lab, subclass=folder,
                        orig_split="", kind="file", container=str(p)))
    items += limit_items(atl, limit)

    # s7 European Flood 2013: hydrologists' relevance lists (pollution-only images are not used)
    eb = DS / "raw" / "eu_flood_2013"
    rel = lambda n: {l.strip() for l in open(eb / "relevance" / n) if l.strip()}
    flooding, irrelevant = rel("flooding.txt"), rel("irrelevant.txt")
    eu = []
    with zipfile.ZipFile(DS / "eu_flood_2013_small.zip") as z:
        for info in z.infolist():
            stem = Path(info.filename).stem
            if info.is_dir() or Path(info.filename).suffix.lower() not in RASTER:
                continue
            lab = "flood" if stem in flooding else ("non_flood" if stem in irrelevant else None)
            if lab:
                eu.append(dict(source="s7_euflood", orig=info.filename, label=lab, subclass="",
                               orig_split="", kind="zip", container=str(DS / "eu_flood_2013_small.zip")))
    items += limit_items(eu, limit)

    # s8 RIWA rivers and s9 weather scenes: all non-flood
    for src, base, pat in (("s8_riwa", DS / "raw" / "franzwagner__riwa", "riwa_v2/**/images/*"),
                           ("s9_weather", DS / "raw" / "jehanbhathena__weather", "dataset/*/*")):
        found = [dict(source=src, orig=str(p.relative_to(base)), label="non_flood", subclass=p.parent.name
                      if src == "s9_weather" else "river", orig_split="", kind="file", container=str(p))
                 for p in sorted(base.glob(pat)) if p.suffix.lower() in RASTER]
        items += limit_items(found, limit)

    # s10-s14: simple folder sources (source, base, glob, label, weak)
    R = DS / "raw"
    simple = [
        ("s10_floodimgds", R / "kabeer2004__flood-images-for-training-disaster-detection-model", "flood/*", "flood", False),
        ("s11_fixedcam", R / "shrimantasatpati__flooded", "Flooded/*/*", "non_flood", False),
        ("s12_cdd", R / "varpit94__disaster-images-dataset", "**/Water_Disaster/**/*", "flood", False),
        ("s13_disaster4", R / "alex1994__natural-disaster-image-dataset", "**/flood/*", "flood", False),
        ("s14_medic", R / "medic", "data/multimodal-deep-learning-disaster-response-mouzannar/multimodal/flood/**/*",
         "flood", False),
        ("s14_medic", R / "medic", "data/aidr_disaster_types/*flood*/**/*", "flood", True),
    ]
    for src, base, pat, lab, weak in simple:
        if not base.exists():
            print(f"  (missing {base.name} - skipped)")
            continue
        found = [dict(source=src, orig=str(p.relative_to(base)), label=lab, subclass=p.parent.name, orig_split="",
                      kind="file", container=str(p), weak=weak)
                 for p in sorted(base.glob(pat)) if p.is_file() and p.suffix.lower() in RASTER]
        items += limit_items(found, limit)

    # s15 CrisisMMD: images from flood events that annotators marked "informative" (weak flood label)
    cb = R / "hf__QCRI__CrisisMMD"
    if cb.exists():
        informative = set()
        for f in cb.glob("informative/*.json"):
            for e in json.load(open(f)):
                if e.get("label") == "informative" and e.get("event_name") in ("srilanka_floods", "hurricane_harvey"):
                    informative.add(e["image_path"])
        cm = [dict(source="s15_crisismmd", orig=str(p.relative_to(cb)), label="flood", subclass=p.parent.parent.name,
                   orig_split="", kind="file", container=str(p), weak=True)
              for p in sorted(cb.glob("data_image/*/*/*")) if str(p.relative_to(cb)) in informative]
        items += limit_items(cm, limit)
    return items


# --------------------------------------------------------------------------- worker
_ZIPS = {}
_PARQ = {}
N = 32
_c = np.cos(np.pi * (2 * np.arange(N)[None, :] + 1) * np.arange(N)[:, None] / (2 * N))
DCT = _c * np.sqrt(2 / N)
DCT[0] /= np.sqrt(2)


def read_bytes(it):
    if it["kind"] == "zip":
        z = _ZIPS.get(it["container"])
        if z is None:
            z = _ZIPS[it["container"]] = zipfile.ZipFile(it["container"])
        return z.read(it["orig"])
    if it["kind"] == "parquet":
        return it["data"]
    return Path(it["container"]).read_bytes()


def phash_bits(img):
    g = np.asarray(img.convert("L").resize((N, N), Image.LANCZOS), dtype=np.float64)
    d = (DCT @ g @ DCT.T)[:8, :8].flatten()
    return d > np.median(d[1:])


def pack(bits):
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def safe_name(it):
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(it["orig"]).stem)[:60]
    tag = hashlib.sha1(it["orig"].encode()).hexdigest()[:8]
    return f"{it['source']}__{stem}_{tag}.jpg"


def process(it):
    rec = {k: v for k, v in it.items() if k != "data"}
    rec.update(status="dropped", reason="", sha256="", phash="", phash_flip="",
               orig_w=0, orig_h=0, n_colours=0, path="")
    ext = Path(it["orig"]).suffix.lower()
    if it["kind"] != "parquet" and ext not in RASTER:
        rec["reason"] = f"unsupported_format{ext}"
        return rec
    try:
        data = read_bytes(it)
        rec["sha256"] = hashlib.sha256(data).hexdigest()
        img = Image.open(io.BytesIO(data))
        rec["orig_w"], rec["orig_h"] = img.size
        if img.format == "JPEG":
            img.draft("RGB", (MAX_SIDE * 2, MAX_SIDE * 2))
        img = ImageOps.exif_transpose(img)
        if img.mode in ("P", "LA", "RGBA") or "transparency" in img.info:
            img = img.convert("RGBA")
            bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            img = Image.alpha_composite(bg, img)
        img = img.convert("RGB")
    except Exception as e:  # unreadable / truncated / bomb
        rec["reason"] = "unreadable:" + type(e).__name__
        return rec
    w, h = img.size
    if min(rec["orig_w"], rec["orig_h"]) < MIN_SIDE:
        rec["reason"] = "too_small"
        return rec
    if max(w, h) / min(w, h) > MAX_ASPECT:
        rec["reason"] = "bad_aspect"
        return rec
    thumb = np.asarray(img.resize((64, 64), Image.BILINEAR)).reshape(-1, 3)
    rec["n_colours"] = int(len(np.unique(thumb @ np.array([65536, 256, 1]))))
    if rec["n_colours"] < MIN_COLOURS:
        rec["reason"] = "graphic_or_flat"
        return rec
    img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    bits = phash_bits(img)
    rec["phash"] = f"{pack(bits):016x}"
    rec["phash_flip"] = f"{pack(phash_bits(ImageOps.mirror(img))):016x}"
    out = PROC / it["label"] / safe_name(it)
    img.save(out, "JPEG", quality=92, optimize=True)
    rec["path"] = str(out.relative_to(ROOT))
    rec["status"] = "kept"
    return rec


# --------------------------------------------------------------------------- dedup helpers
class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def close_pairs(h, hf, maxd, chunk=512):
    """All pairs (i<j) whose pHash (or mirrored pHash) distance <= maxd. Returns list of (i, j, d)."""
    pairs = []
    n = len(h)
    for s in range(0, n, chunk):
        q = h[s:s + chunk, None]
        qf = hf[s:s + chunk, None]
        d = np.minimum(np.bitwise_count(q ^ h[None, :]), np.bitwise_count(qf ^ h[None, :]))
        ii, jj = np.nonzero(d <= maxd)
        ii = ii + s
        m = jj > ii
        for i, j in zip(ii[m], jj[m]):
            pairs.append((int(i), int(j), int(d[i - s, j])))
    return pairs


def contact_sheet(tiles, out, cols=8, size=160):
    """tiles: list of (path, caption). Writes one grid image for eyeballing."""
    from PIL import ImageDraw
    if not tiles:
        return
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * size, rows * (size + 14)), "white")
    draw = ImageDraw.Draw(sheet)
    for n, (p, cap) in enumerate(tiles):
        x, y = (n % cols) * size, (n // cols) * (size + 14)
        try:
            with Image.open(ROOT / p) as im:
                im = im.convert("RGB")
                im.thumbnail((size - 4, size - 4))
                sheet.paste(im, (x + 2, y + 2))
        except Exception:
            pass
        draw.text((x + 2, y + size), cap[:26], fill="black")
    sheet.save(out, quality=85)


def review_page(rows, out):
    """Self-contained HTML page for deciding the label of held-out images; exports label_overrides CSV."""
    items = [dict(sha=r["sha256"], img=f"suspect/{r['sha256'][:20]}.jpg", label=r["label"], source=r["source"],
                  sub=r["subclass"], fs=round(r["flood_score"], 3), orig=r["orig"]) for r in rows]
    items.sort(key=lambda d: (d["label"], d["source"], d["fs"]))
    html = """<!doctype html><html><head><meta charset="utf-8"><title>SAGE label review</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
body{font:14px system-ui,sans-serif;margin:0;background:#f4f4f2;color:#1b1b1b}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;z-index:2;display:flex;gap:16px;align-items:center;flex-wrap:wrap}
h1{font-size:16px;margin:0}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px;padding:16px}
.card{background:#fff;border:2px solid #ddd;border-radius:8px;overflow:hidden}.card img{width:100%;height:170px;object-fit:cover;display:block;cursor:zoom-in}
.meta{padding:6px 8px;font-size:12px;color:#555}.btns{display:flex}.btns button{flex:1;border:0;border-top:1px solid #ddd;padding:8px 0;cursor:pointer;background:#fafafa;font-size:13px}
.card[data-d=flood]{border-color:#1f6fd1}.card[data-d=non_flood]{border-color:#2e9d57}.card[data-d=drop]{border-color:#c0392b;opacity:.6}
.card[data-d=flood] .b-flood{background:#1f6fd1;color:#fff}.card[data-d=non_flood] .b-non_flood{background:#2e9d57;color:#fff}.card[data-d=drop] .b-drop{background:#c0392b;color:#fff}
#big{position:fixed;inset:0;background:rgba(0,0,0,.85);display:none;align-items:center;justify-content:center;z-index:5}#big img{max-width:95vw;max-height:95vh}
.dl{background:#1b1b1b;color:#fff;border:0;border-radius:6px;padding:8px 14px;cursor:pointer}
</style></head><body>
<header><h1>SAGE label review</h1><span id="count"></span>
<span>Is there <b>visible flooding</b> (water where it should not be: streets, houses, fields)? Normal rivers/lakes = Not flood. Screenshots, text, drawings = Junk.</span>
<button class="dl" onclick="dl()">Download decisions CSV</button></header>
<div class="grid" id="g"></div><div id="big" onclick="this.style.display='none'"><img></div>
<script>
const ITEMS = __ITEMS__;
let dec = {}; try { dec = JSON.parse(localStorage.getItem('sage_review') || '{}'); } catch (e) {}
const g = document.getElementById('g');
function save(){ try { localStorage.setItem('sage_review', JSON.stringify(dec)); } catch (e) {} count(); }
function count(){ document.getElementById('count').textContent = Object.keys(dec).length + ' / ' + ITEMS.length + ' decided'; }
for (const it of ITEMS) {
  const c = document.createElement('div'); c.className = 'card'; if (dec[it.sha]) c.dataset.d = dec[it.sha];
  c.innerHTML = `<img loading="lazy" src="${it.img}"><div class="meta">now: <b>${it.label}</b> · ${it.source} ${it.sub} · CLIP flood ${it.fs}</div>
  <div class="btns"><button class="b-flood">Flood</button><button class="b-non_flood">Not flood</button><button class="b-drop">Junk</button></div>`;
  c.querySelector('img').onclick = () => { const b = document.getElementById('big'); b.querySelector('img').src = it.img; b.style.display = 'flex'; };
  for (const d of ['flood', 'non_flood', 'drop']) c.querySelector('.b-' + d).onclick = () => {
    if (dec[it.sha] === d) { delete dec[it.sha]; delete c.dataset.d; } else { dec[it.sha] = d; c.dataset.d = d; } save(); };
  g.appendChild(c);
}
count();
function dl(){
  const rows = ['sha256,decision'].concat(Object.entries(dec).map(([s, d]) => s + ',' + d));
  const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([rows.join('\\n') + '\\n'], {type: 'text/csv'}));
  a.download = 'label_overrides_review.csv'; a.click();
}
</script></body></html>"""
    out.write_text(html.replace("__ITEMS__", json.dumps(items)))


def components(n, pairs):
    dsu = DSU(n)
    for i, j, _ in pairs:
        dsu.union(i, j)
    return [dsu.find(i) for i in range(n)]


# --------------------------------------------------------------------------- split
def assign_splits(kept, group_of):
    groups = defaultdict(list)
    for k, r in enumerate(kept):
        groups[group_of[k]].append(k)
    split_of_group = {}
    strata = defaultdict(list)
    for g, members in groups.items():
        dc = set().union(*(kept[k]["dc_splits"] for k in members))
        if dc:  # DisasterClassification copies keep that dataset's split; train wins if mixed
            split_of_group[g] = "train" if "train" in dc else ("val" if "val" in dc else "test")
            continue
        labs = Counter(kept[k]["label"] for k in members)
        key = (labs.most_common(1)[0][0], kept[members[0]]["source"])
        strata[key].append(g)
    rng = random.Random(SEED)
    for key in sorted(strata):
        gs = strata[key]
        rng.shuffle(gs)
        gs.sort(key=lambda g: -len(groups[g]))
        total = sum(len(groups[g]) for g in gs)
        have = Counter()
        for g in gs:
            best = max(SPLIT, key=lambda s: SPLIT[s] * total - have[s])
            split_of_group[g] = best
            have[best] += len(groups[g])
    return [split_of_group[group_of[k]] for k in range(len(kept))]


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="max images per source (for a quick test)")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    t0 = time.time()

    for need in ("archive.zip", "archive(1).zip", "Flood10k.zip"):
        if not (DS / need).exists():
            sys.exit(f"missing {DS / need}")
    # always rebuild from scratch, so no stale files from an earlier run can remain
    for d in (PROC, REVIEW):
        if d.exists():
            shutil.rmtree(d)
    for lab in ("flood", "non_flood"):
        (PROC / lab).mkdir(parents=True)
    REVIEW.mkdir(parents=True)

    items = collect(args.limit)
    print(f"{len(items)} candidate files", dict(Counter(i["source"] for i in items)))

    recs = []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(process, items, chunksize=16), 1):
            recs.append(r)
            if k % 2000 == 0:
                print(f"  processed {k}/{len(items)}  ({time.time() - t0:.0f}s)", flush=True)
    order = {s: i for i, s in enumerate(SOURCES)}
    recs.sort(key=lambda r: (order[r["source"]], r["orig"]))
    for r in recs:
        r.update(dup_of="", dup_dist="", group="", split="", file=r["path"],
                 dc_splits={r["orig_split"]} if r["source"] == "s3_disastercls" else set())
    dup_pairs = []  # (dropped, kept, distance) for the review sheet

    def drop(r, reason, best=None, dist=""):
        """Mark r as dropped. Its file is deleted only at the end (after the review sheets)."""
        r["status"], r["reason"], r["path"] = "dropped", reason, ""
        if best is not None:
            r["dup_of"], r["dup_dist"] = best["orig"], dist
            best["dc_splits"] |= r["dc_splits"]   # remember every split a copy came from
            if reason == "near_dup":
                dup_pairs.append((r, best, dist))

    def relabel(r, lab):
        if r["label"] != lab:
            new = PROC / lab / Path(r["file"]).name
            (ROOT / r["file"]).rename(new)
            r["file"] = str(new.relative_to(ROOT))
            r["path"] = r["file"] if r["status"] == "kept" else ""
            r["label"] = lab

    # ---- manual label decisions from the review page (data/label_overrides.csv, keyed by sha256)
    overrides = {}
    for f in sorted(OUT.glob("label_overrides*.csv")):   # later files win
        overrides.update({o["sha256"]: o["decision"] for o in csv.DictReader(open(f))
                          if o.get("decision") in ("flood", "non_flood", "drop")})
    for r in recs:
        r["override"] = overrides.get(r["sha256"], "") if r["status"] == "kept" else ""
        if r["override"] in ("flood", "non_flood"):
            relabel(r, r["override"])
        elif r["override"] == "drop":
            drop(r, "manual_drop")
    print(f"{len(overrides)} manual label decisions loaded")

    def trust_labels(rs):
        """Copies of one picture with different labels: an expert-labelled source decides."""
        expert = {r["label"] for r in rs if r["source"] in TRUSTED and not r["override"]}
        if len(expert) == 1 and len({r["label"] for r in rs}) > 1:
            lab = next(iter(expert))
            for r in rs:
                relabel(r, lab)
                r["trusted_relabel"] = 1

    def hdist(a, b):
        x, y, yf = int(a["phash"], 16), int(b["phash"], 16), int(b["phash_flip"], 16)
        return min(bin(x ^ y).count("1"), bin(x ^ yf).count("1"))

    def better(a, b):  # prefer higher resolution, then source priority
        return (-(a["orig_w"] * a["orig_h"]), order[a["source"]]) < (-(b["orig_w"] * b["orig_h"]), order[b["source"]])

    # ---- exact duplicates (identical file bytes)
    by_sha = defaultdict(list)
    for r in recs:
        if r["status"] == "kept":
            by_sha[r["sha256"]].append(r)
    conflicts = []
    for rs in by_sha.values():
        if len(rs) < 2:
            continue
        trust_labels(rs)
        if len({r["label"] for r in rs}) > 1:
            conflicts.append(rs)
            for r in rs:
                drop(r, "label_conflict")
            continue
        best = min(rs, key=lambda r: (order[r["source"]], r["orig"]))
        for r in rs:
            if r is not best:
                drop(r, "exact_dup", best, 0)

    # ---- near duplicates (same picture re-encoded / resized / mirrored)
    kept = [r for r in recs if r["status"] == "kept"]
    h = np.array([int(r["phash"], 16) for r in kept], dtype=np.uint64)
    hf = np.array([int(r["phash_flip"], 16) for r in kept], dtype=np.uint64)
    pairs = close_pairs(h, hf, GROUP_DIST)
    comp = components(len(kept), [p for p in pairs if p[2] <= NEAR_DUP])
    clusters = defaultdict(list)
    for k, c in enumerate(comp):
        clusters[c].append(k)
    for ks in clusters.values():
        if len(ks) < 2:
            continue
        rs = [kept[k] for k in ks]
        manual = {r["override"] for r in rs if r["override"] in ("flood", "non_flood")}
        if len(manual) == 1:  # a reviewed copy decides the label of its look-alike copies
            lab = next(iter(manual))
            for r in rs:
                relabel(r, lab)
        else:
            trust_labels(rs)
        if len({r["label"] for r in rs}) > 1:
            conflicts.append(rs)
            for r in rs:
                drop(r, "label_conflict")
            continue
        best = rs[0]
        for r in rs[1:]:
            if better(r, best):
                best = r
        for r in rs:
            if r is not best:
                drop(r, "near_dup", best, hdist(r, best))

    # ---- non-photos (screenshots, memes, posters, maps, text) flagged by scripts/clip_audit.py
    # ---- CLIP checks (scripts/clip_audit.py): non-photos and labels CLIP strongly disagrees with.
    # Images with a manual decision are exempt. Suspect images are held out until reviewed.
    scores_file = OUT / "clip_scores.csv"
    unscored = 0
    clip_rows = {}
    if scores_file.exists():
        clip_rows = {s["sha256"]: (n, s) for n, s in enumerate(csv.DictReader(open(scores_file)))}
        for r in kept:
            if r["status"] != "kept" or r["override"]:
                continue
            hit = clip_rows.get(r["sha256"])
            if hit is None:
                unscored += 1
                continue
            s = hit[1]
            r["flood_score"], r["nonphoto"] = float(s["flood_score"]), float(s["nonphoto"])
            if r["source"] not in NONPHOTO_EXEMPT and r["nonphoto"] >= NONPHOTO_DROP[r["source"] in SOCIAL]:
                drop(r, "non_photo")
            elif r.get("weak") and r["label"] == "flood" and r["flood_score"] < WEAK_FLOOD_MIN:
                drop(r, "weak_unconfirmed")
            elif (r["label"] == "flood" and r["flood_score"] < SUSPECT_FLOOD) or \
                 (r["label"] == "non_flood" and r["flood_score"] > SUSPECT_NONFLOOD):
                drop(r, "suspect_label")
        print(f"CLIP filters applied ({unscored} kept images have no CLIP score yet)")
    else:
        print("no data/clip_scores.csv yet - CLIP filters skipped")

    # ---- leakage groups among the survivors: pHash look-alikes + same scene by CLIP embedding
    alive = [k for k, r in enumerate(kept) if r["status"] == "kept"]
    idx = {k: n for n, k in enumerate(alive)}
    gpairs = [(idx[i], idx[j], d) for i, j, d in pairs if i in idx and j in idx]
    final = [kept[k] for k in alive]
    emb_file = OUT / "clip_embeddings.npy"
    if clip_rows and emb_file.exists():
        E = np.load(emb_file)
        have = [(n, clip_rows[r["sha256"]][0]) for n, r in enumerate(final) if r["sha256"] in clip_rows]
        fi = np.array([a for a, _ in have])
        X = E[[b for _, b in have]].astype(np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        before = len(gpairs)
        for s in range(0, len(X), 2048):
            ii, jj = np.nonzero(X[s:s + 2048] @ X.T >= SCENE_COS)
            ii += s
            m = jj > ii
            gpairs += [(int(fi[i]), int(fi[j]), -1) for i, j in zip(ii[m], jj[m])]
        print(f"same-scene pairs from CLIP: {len(gpairs) - before}")
    gcomp = components(len(final), gpairs)
    gid = {c: n for n, c in enumerate(dict.fromkeys(gcomp))}
    group_of = [gid[c] for c in gcomp]
    for r, g in zip(final, group_of):
        r["group"] = g
    for r, s in zip(final, assign_splits(final, group_of)):
        r["split"] = s
    # ref_seen: a copy of this picture (or a look-alike in its group) is in the reference
    # models' training data (DisasterClassification train/val)
    gseen = defaultdict(bool)
    for r in final:
        gseen[r["group"]] |= bool(r["dc_splits"] & {"train", "val"})
    for r in recs:
        r["ref_seen"] = int(gseen[r["group"]]) if r["status"] == "kept" else ""
        r["dc_splits"] = "|".join(sorted(r["dc_splits"])) if isinstance(r["dc_splits"], set) else r["dc_splits"]

    # ---- review sheets (before dropped files are deleted)
    rng = random.Random(SEED)
    border = [p for p in dup_pairs if p[2] >= 3]
    rng.shuffle(border)
    tiles = []
    for a, b, d in border[:40]:
        tiles += [(a["file"], f"DROP d={d} {a['source']}"), (b["file"], f"KEEP {b['source']}")]
    contact_sheet(tiles, REVIEW / "near_dup_pairs_d3-4.jpg", cols=8)
    tiles = [(r["file"], f"{n} {r['label']} {r['source']}") for n, rs in enumerate(conflicts) for r in rs]
    contact_sheet(tiles[:96], REVIEW / "label_conflicts.jpg", cols=8)
    for (s, l) in sorted({(r["source"], r["label"]) for r in final}):
        pool_ = [r for r in final if r["source"] == s and r["label"] == l]
        pick = rng.sample(pool_, min(80, len(pool_)))
        contact_sheet([(r["file"], Path(r["orig"]).name[:22]) for r in pick], REVIEW / f"sample_{s}_{l}.jpg", cols=10)
    suspects = [r for r in recs if r["reason"] == "suspect_label"]
    if suspects:
        (REVIEW / "suspect").mkdir()
        for r in suspects:
            shutil.copy(ROOT / r["file"], REVIEW / "suspect" / f"{r['sha256'][:20]}.jpg")
        review_page(suspects, REVIEW / "label_review.html")
    for r in recs:
        if r["status"] != "kept" and r["file"]:
            (ROOT / r["file"]).unlink(missing_ok=True)

    # ---- write outputs
    cols = ["status", "reason", "source", "subclass", "orig", "orig_split", "dc_splits", "label", "path",
            "split", "group", "ref_seen", "override", "weak", "nonphoto", "flood_score", "dup_of", "dup_dist", "orig_w", "orig_h", "n_colours", "sha256", "phash"]
    with open(OUT / "catalog.csv", "w", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(recs)
    with open(OUT / "splits.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["path", "label", "split", "source", "subclass", "group", "ref_seen",
                               "dc_splits", "orig_w", "orig_h"], extrasaction="ignore")
        w.writeheader()
        w.writerows(sorted(final, key=lambda r: (r["split"], r["label"], r["path"])))
    with open(REVIEW / "label_conflicts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["conflict_id", "source", "orig", "label"])
        for n, rs in enumerate(conflicts):
            for r in rs:
                w.writerow([n, r["source"], r["orig"], r["label"]])

    # ---- verification
    problems = []
    for r in final:
        p = ROOT / r["path"]
        if not p.is_file():
            problems.append(f"missing {p}")
    on_disk = {str(p.relative_to(ROOT)) for p in PROC.rglob("*.jpg")}
    listed = {r["path"] for r in final}
    if on_disk - listed:
        problems.append(f"{len(on_disk - listed)} files on disk not in splits.csv")
    gsplits = defaultdict(set)
    for r in final:
        gsplits[r["group"]].add(r["split"])
    leaks = sum(1 for s in gsplits.values() if len(s) > 1)
    if leaks:
        problems.append(f"{leaks} groups span more than one split")
    for r in random.Random(SEED).sample(final, min(500, len(final))):
        try:
            with Image.open(ROOT / r["path"]) as im:
                im.verify()
        except Exception as e:
            problems.append(f"cannot open {r['path']}: {e}")

    gsize = Counter(group_of)
    report = {
        "sources": SOURCE_INFO,
        "candidates": len(recs),
        "kept": len(final),
        "dropped_by_reason": dict(Counter(r["reason"].split(":")[0] for r in recs if r["status"] != "kept")),
        "kept_by_source_label": {f"{s}/{l}": n for (s, l), n in sorted(Counter((r["source"], r["label"]) for r in final).items())},
        "split_by_label": {f"{s}/{l}": n for (s, l), n in sorted(Counter((r["split"], r["label"]) for r in final).items())},
        "label_conflict_sets": len(conflicts),
        "relabelled_by_expert_source": sum(1 for r in recs if r.get("trusted_relabel")),
        "clip_filter": "applied" if scores_file.exists() else "not applied",
        "manual_decisions": len(overrides),
        "held_for_review": len(suspects),
        "unscored_by_clip": unscored,
        "ref_seen_by_split": dict(Counter(r["split"] for r in final if r["ref_seen"])),
        "groups": len(gsize),
        "largest_group": max(gsize.values()) if gsize else 0,
        "groups_with_2plus": sum(1 for v in gsize.values() if v > 1),
        "settings": dict(MAX_SIDE=MAX_SIDE, MIN_SIDE=MIN_SIDE, MAX_ASPECT=MAX_ASPECT, MIN_COLOURS=MIN_COLOURS,
                         NEAR_DUP=NEAR_DUP, GROUP_DIST=GROUP_DIST, SPLIT=SPLIT, SEED=SEED, limit=args.limit),
        "verification_problems": problems[:50],
        "seconds": round(time.time() - t0),
    }
    (OUT / "prep_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if problems:
        sys.exit("VERIFICATION FAILED - see prep_report.json")
    print("verification OK: every path in splits.csv exists, no group spans two splits")


if __name__ == "__main__":
    main()
