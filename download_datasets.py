"""
FloodSafe - download extra datasets onto the GPU computer.

Run from inside the FloodSafe folder:
    pip install --upgrade kaggle huggingface_hub
    python download_datasets.py

Kaggle needs an API token saved in  C:\\Users\\<you>\\.kaggle\\access_token
(or in the KAGGLE_API_TOKEN environment variable).
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "datasets" / "raw"      # images used for training
MODELS = ROOT / "reference_models"   # other people's trained models (for comparison only)

# Kaggle datasets: (slug, what it adds)
KAGGLE = [
    ("hhrclemson/flooding-image-dataset", "flood / non-flood street & area photos (your link)"),
    ("saurabhshahane/roadway-flooding-image-dataset", "flooded roads - matches the road-safety use case"),
    ("puneet6060/intel-image-classification", "NON-flood scenes: street, buildings, sea, forest, mountain, glacier"),
]

# Hugging Face repos. Dataset repos go to datasets/raw, model repos (trained
# classifiers, kept only for comparison) go to reference_models.
HF_MODELS = [
    "TheNetherWatcher/DisasterClassification",   # dataset: several disaster types, flood class used
    "prithivMLmods/Flood-Image-Detection",       # model
    "adipawar1234/Flood-Image-Detection",        # model
]


def kaggle_download(slug: str) -> bool:
    out = RAW / slug.replace("/", "__")
    if out.exists() and any(out.iterdir()):
        print(f"  already downloaded -> {out}")
        return True
    out.mkdir(parents=True, exist_ok=True)
    exe = shutil.which("kaggle")
    base = [exe] if exe else [sys.executable, "-c", "from kaggle.cli import main; main()"]
    cmd = base + ["datasets", "download", "-d", slug, "-p", str(out), "--unzip"]
    r = subprocess.run(cmd)
    if r.returncode != 0:
        shutil.rmtree(out, ignore_errors=True)
        return False
    return True


def hf_download(repo: str) -> bool:
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    # Use the dataset repo if one exists under this name, otherwise the model repo.
    for repo_type, base in (("dataset", RAW), ("model", MODELS)):
        try:
            api.repo_info(repo, repo_type=repo_type)
        except Exception:
            continue
        out = base / ("hf__" + repo.replace("/", "__"))
        snapshot_download(repo, repo_type=repo_type, local_dir=out)
        print(f"  {repo_type} repo -> {out}")
        return True
    return False


def count_images(folder: Path) -> int:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    n = sum(1 for p in folder.rglob("*") if p.suffix.lower() in exts)
    if n == 0 and any(folder.rglob("*.parquet")):
        print(f"  note: {folder.name} is stored as .parquet (images inside); the prep script will extract them")
    return n


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    failed = []

    for slug, why in KAGGLE:
        print(f"\n[Kaggle] {slug}  ({why})")
        if not kaggle_download(slug):
            failed.append(slug)

    for repo in HF_MODELS:
        print(f"\n[Hugging Face] {repo}")
        try:
            if not hf_download(repo):
                failed.append(repo)
        except Exception as e:
            print(f"  error: {e}")
            failed.append(repo)

    print("\n===== Summary =====")
    for d in sorted(RAW.iterdir()):
        if d.is_dir():
            print(f"  {d.name:55s} {count_images(d):7d} images")
    for d in sorted(MODELS.iterdir()):
        if d.is_dir():
            files = [p.name for p in d.rglob("*") if p.is_file()][:6]
            print(f"  [model] {d.name:47s} {files}")
    if failed:
        print("\nFAILED (check the token / slug, or download by hand):")
        for f in failed:
            print("  -", f)


if __name__ == "__main__":
    main()
