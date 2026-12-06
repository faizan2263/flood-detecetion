"""
Score every kept image with CLIP (zero-shot) to find non-photos and likely label errors.

    .venv/bin/python -I scripts/clip_audit.py

Reads data/catalog.csv (kept rows), writes data/clip_scores.csv keyed by sha256:
  nonphoto     - probability the image is a screenshot / meme / poster / map / chart / text / drawing
  top_kind     - the best-matching prompt
  flood_score  - probability of "flood" prompts vs "normal scene" prompts (photos only, for review)
and review contact sheets in data/review/clip_*.jpg.
prepare_dataset.py drops images with nonphoto >= NONPHOTO_DROP when clip_scores.csv exists.
"""
import csv
import random
import sys
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPModel, CLIPProcessor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from prepare_dataset import contact_sheet  # noqa: E402

MODEL = ROOT / "models" / "clip-vit-large-patch14"
PHOTO = [
    "a photo of an outdoor scene", "a photo of a street", "a photo of a river", "a photo of a lake",
    "a photo of a flooded area", "a photo of buildings", "a photo of mountains", "a photo of the sea",
    "a photo of people", "a photo taken indoors", "a photo of a car", "a photo of an animal",
    "a photo of food", "a close-up photo of an object", "an aerial photo of a town", "a webcam image of a river",
]
NONPHOTO = [
    "a screenshot of a phone or computer screen", "a screenshot of a tweet or social media post",
    "a meme with text", "a poster or advertisement", "a map", "a weather radar or satellite weather map",
    "a chart, graph or table", "a document or page of text", "a logo or icon", "a cartoon or drawing",
    "an image of text on a plain background", "a collage of several photos", "a TV news screenshot",
]
FLOOD = ["a photo of a flood", "a photo of a flooded street", "a photo of flood water around houses",
         "a photo of an overflowing river flooding the land", "a photo of cars half submerged in flood water"]
# "not flood" alternatives must cover what disaster tweets show besides water, otherwise CLIP picks "flood"
# for anything disaster-related (donations, group photos, storm debris)
NORMAL = ["a photo of a river at normal water level", "a photo of a dry street", "a photo of a calm lake",
          "a photo of a normal landscape", "a photo of a street after rain with puddles", "a photo of the sea",
          "a photo of a car on a dry road", "a photo of people indoors", "a group photo of people posing",
          "a portrait photo of a person", "a photo of boxes of donated supplies", "a photo of storm damage and debris "
          "without water", "a photo of a destroyed house", "a photo of a cloudy sky", "a photo of a newspaper page",
          "a photo of firefighters or soldiers standing on dry ground"]


class DS(Dataset):
    def __init__(self, rows, proc):
        self.rows, self.proc = rows, proc

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img = Image.open(ROOT / self.rows[i]["path"]).convert("RGB")
        return self.proc(images=img, return_tensors="pt")["pixel_values"][0]


def emb(o):
    # transformers >= 5 returns an output object; pooler_output is the projected embedding
    return o if torch.is_tensor(o) else o.pooler_output


@torch.no_grad()
def text_feats(model, proc, prompts, dev):
    t = proc(text=prompts, return_tensors="pt", padding=True).to(dev)
    f = emb(model.get_text_features(**t))
    return f / f.norm(dim=-1, keepdim=True)


@torch.no_grad()
def main():
    dev = "cuda"
    rows = [r for r in csv.DictReader(open(ROOT / "data" / "catalog.csv")) if r["status"] == "kept"]
    print(len(rows), "kept images to score")
    model = CLIPModel.from_pretrained(MODEL, torch_dtype=torch.float16).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(MODEL)
    kinds = PHOTO + NONPHOTO
    tk, tf = text_feats(model, proc, kinds, dev), text_feats(model, proc, FLOOD + NORMAL, dev)
    scale = model.logit_scale.exp()
    dl = DataLoader(DS(rows, proc.image_processor), batch_size=128, num_workers=16)
    out = []
    embs = []
    k = 0
    for x in dl:
        f = emb(model.get_image_features(pixel_values=x.to(dev, torch.float16)))
        f = f / f.norm(dim=-1, keepdim=True)
        embs.append(f.half().cpu())
        pk = (scale * f @ tk.T).softmax(-1).float().cpu()
        pf = (scale * f @ tf.T).softmax(-1).float().cpu()
        for a, b in zip(pk, pf):
            r = rows[k]
            k += 1
            out.append(dict(sha256=r["sha256"], path=r["path"], source=r["source"], label=r["label"],
                            nonphoto=round(float(a[len(PHOTO):].sum()), 4),
                            top_kind=kinds[int(a.argmax())],
                            flood_score=round(float(b[:len(FLOOD)].sum()), 4)))
        if k % 5000 < 128:
            print(f"  {k}/{len(rows)}", flush=True)
    # image embeddings, row-aligned with clip_scores.csv (used for same-scene grouping)
    import numpy as np
    np.save(ROOT / "data" / "clip_embeddings.npy", torch.cat(embs).numpy())
    with open(ROOT / "data" / "clip_scores.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(out[0]))
        w.writeheader()
        w.writerows(out)

    # ---- summary + review sheets
    rv = ROOT / "data" / "review"
    rng = random.Random(0)
    print("\nnon-photo share by source/label (nonphoto >= 0.5):")
    for key in sorted({(o["source"], o["label"]) for o in out}):
        g = [o for o in out if (o["source"], o["label"]) == key]
        print(f"  {key[0]:16s} {key[1]:10s} {sum(o['nonphoto'] >= 0.5 for o in g):6d} / {len(g)}")
    for lo, hi, name in ((0.5, 1.01, "clip_nonphoto"), (0.35, 0.65, "clip_nonphoto_borderline")):
        g = [o for o in out if lo <= o["nonphoto"] < hi]
        pick = rng.sample(g, min(100, len(g)))
        contact_sheet([(o["path"], f"{o['nonphoto']:.2f} {o['top_kind'][2:20]}") for o in pick], rv / f"{name}.jpg", cols=10)
    photos = [o for o in out if o["nonphoto"] < 0.5]
    fl = sorted((o for o in photos if o["label"] == "flood"), key=lambda o: o["flood_score"])[:100]
    nf = sorted((o for o in photos if o["label"] == "non_flood"), key=lambda o: -o["flood_score"])[:100]
    contact_sheet([(o["path"], f"{o['flood_score']:.2f} {o['source']}") for o in fl], rv / "clip_flood_label_looks_normal.jpg", cols=10)
    contact_sheet([(o["path"], f"{o['flood_score']:.2f} {o['source']}") for o in nf], rv / "clip_nonflood_label_looks_flood.jpg", cols=10)
    print("flood-labelled photos with flood_score < 0.2:", sum(o["flood_score"] < 0.2 for o in photos if o["label"] == "flood"))
    print("non-flood photos with flood_score > 0.8:", sum(o["flood_score"] > 0.8 for o in photos if o["label"] == "non_flood"))


if __name__ == "__main__":
    main()
