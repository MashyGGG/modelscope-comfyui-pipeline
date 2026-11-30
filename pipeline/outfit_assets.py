from importlib import metadata
import sys
import time

from .common import ROOT, atomic_json, checked_path, fingerprint, load_data, paths, run, runtime_tag, sha256
from .models import valid


REQUIREMENTS = ROOT / "requirements-outfit.txt"
MANIFEST = ROOT / "config/outfit-assets.yaml"
PACKAGES = ("fashn-vton", "fashn-human-parser", "onnxruntime-gpu", "opencv-python", "torch", "torchvision")


def asset_root(c):
    return paths(c)["cache"] / "outfit"


def assets():
    return load_data(MANIFEST)["assets"]


def identity():
    return fingerprint({"weights": assets(), "requirements": sha256(REQUIREMENTS),
                        "constraints": sha256(ROOT / "constraints.txt")})


def package_versions():
    return {name: metadata.version(name) for name in PACKAGES}


def marker_path(c):
    return paths(c)["state"] / "environments" / f"{runtime_tag()}-outfit.json"


def verify(c):
    marker = marker_path(c)
    try:
        expected = {"identity": identity(), "packages": package_versions()} if marker.is_file() else None
    except metadata.PackageNotFoundError:
        expected = None
    if expected is None or load_data(marker) != expected:
        raise RuntimeError("Outfit runtime missing or changed; run bash oneclick.sh --prepare-outfit first")
    root = asset_root(c)
    for asset in assets():
        path = checked_path(root, f"{asset['directory']}/{asset['file']}")
        if not valid(path, asset):
            raise RuntimeError(f"Missing or changed outfit asset: {path}; run bash oneclick.sh --prepare-outfit")
    return expected


def prepare(c):
    attempts = int(c["download_attempts"])
    if attempts < 1:
        raise ValueError("download_attempts must allow at least one attempt")
    marker = marker_path(c)
    current = load_data(marker) if marker.is_file() else {}
    try:
        reusable = current == {"identity": identity(), "packages": package_versions()}
    except metadata.PackageNotFoundError:
        reusable = False
    if not reusable:
        run([sys.executable, "-m", "pip", "install", "-r", REQUIREMENTS, "-c", ROOT / "constraints.txt",
             "--index-url", c["pypi_index_url"], "--timeout", c["pip_timeout"], "--retries", c["pip_retries"]])
        run([sys.executable, "-m", "pip", "check"])
        run([sys.executable, "-c", "from fashn_vton import TryOnPipeline; from fashn_human_parser import FashnHumanParser"])
    root = asset_root(c)
    for asset in assets():
        path = checked_path(root, f"{asset['directory']}/{asset['file']}")
        if valid(path, asset):
            continue
        if path.exists():
            raise RuntimeError(f"Existing invalid outfit asset preserved: {path}")
        from huggingface_hub import hf_hub_download

        for attempt in range(1, attempts + 1):
            print(f"[START] Outfit asset {asset['repo']}/{asset['file']} at {asset['revision']} (attempt {attempt})", flush=True)
            try:
                hf_hub_download(repo_id=asset["repo"], filename=asset["file"], revision=asset["revision"],
                                local_dir=path.parent, token=False)
            except Exception as exc:
                if attempt == attempts:
                    raise RuntimeError(f"Outfit download failed: {asset['repo']}/{asset['file']} ({type(exc).__name__})") from None
                time.sleep(min(2 * attempt, 10))
            else:
                if not valid(path, asset):
                    raise RuntimeError(f"Outfit size/SHA256 mismatch: {path}")
                break
    atomic_json(marker, {"identity": identity(), "packages": package_versions()})
    print("[PASS] Outfit environment and assets verified", flush=True)
