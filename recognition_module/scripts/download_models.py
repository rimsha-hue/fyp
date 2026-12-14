"""Download the frozen model files and check their SHA-256 (refuses any file that does not match).

  python scripts/download_models.py                 # final_b1 (the default model) + MediaPipe pose model
  python scripts/download_models.py --all           # all 12 checkpoints (6 models x 2 seeds, ~440 MB)
  python scripts/download_models.py --model final_a2   # only one other model
  python scripts/download_models.py --verify-only   # only check files already on disk (no network)

Checkpoints come from the GitHub Releases of this repo (final_b1: `recognition-v1.1`, all others:
`recognition-v1.0`) and are saved where the code
expects them: results/final_<model>/<file>.pt. The MediaPipe pose model comes from Google
(pinned version 1, the file used for training) and is saved as models/pose_landmarker_heavy.task.
While the repo is private, downloading needs the GitHub CLI logged in (`gh auth login`) or a
GITHUB_TOKEN environment variable with read access.

Model weights: CC BY-NC-SA 4.0, research / non-commercial use only, same licence for adaptations (see README, "Licences").
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = os.environ.get("RECOGNITION_REPO", "rimsha-hue/fyp")
TAG = os.environ.get("RECOGNITION_RELEASE", "recognition-v1.0")
TAG_B1 = os.environ.get("RECOGNITION_RELEASE_B1", "recognition-v1.1")
DEFAULT = "final_b1"

# (folder, file, bytes, sha256)
CHECKPOINTS = [
    ("final_b1", "final_b1_s0_last.pt", 1355866, "f3547086e3facb741a85d182fcf31d935007fd90cb6bfd50c2b3eef39405c41b"),
    ("final_b1", "final_b1_s1_last.pt", 1355866, "4d0ab36c4a76bd1d072274099730c86183ef3b2fb2aed5a452c74c37d3c39aea"),
    ("final_a2", "final_a2_s0_last.pt", 1355866, "4bd0704b722c6a68edb150e9dcac0545a2960794b16e186fba0f88c69762e85b"),
    ("final_a2", "final_a2_s1_last.pt", 1355866, "6aa30435251f38bac7281b4526297d6ebddf9dded533b461c1f0e41132609b88"),
    ("final_original", "final_original_s0_last.pt", 1554906, "848fb0289e89ff05a3888d05f58e98cd88055f52040774c5a784091c6d2e3f26"),
    ("final_original", "final_original_s1_last.pt", 1554906, "2fb5367418f474bc7d10aafe565ea3ce8bd585bdff2d78350c5f9fcb45806a17"),
    ("final_ctrgcn", "final_ctrgcn_s0_last.pt", 5990232, "295a937401261be1b2f5def440a8ad87467c86d7ba2d3061fff585be324ae3b2"),
    ("final_ctrgcn", "final_ctrgcn_s1_last.pt", 5990232, "a57d79f48e2ad3e5497c0b4d02b56fed4e7227eda5860f82a8d0804d859ae9b6"),
    ("final_stgcn", "final_stgcn_s0_last.pt", 12400394, "4a109063e95ee2add39dba7bb6a556ec2b143d0cad9cefa4a01d4cd03e7e26ce"),
    ("final_stgcn", "final_stgcn_s1_last.pt", 12400394, "a695adedbc52eb52f8d73d8dbd25b15875dd7112b232513462654906310d2be0"),
    ("final_vjepa2", "final_vjepa2_s0_last.pt", 197402136, "cf3cc0dc7f58146762b6824e84309db596ddd1386b78c7fee15f3f12dc22761e"),
    ("final_vjepa2", "final_vjepa2_s1_last.pt", 197402136, "89c00f9652c9c06974feb750e0f7b696129b54f5b31ccd852c49bcf5eb0fa615"),
]
POSE = ("models/pose_landmarker_heavy.task", 30664242,
        "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/"
        "pose_landmarker_heavy.task")


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def gh_exe() -> str | None:
    for c in (shutil.which("gh"), r"C:\Program Files\GitHub CLI\gh.exe"):
        if c and Path(c).exists():
            return c
    return None


def fetch_release_asset(name: str, out: Path) -> None:
    """Release asset -> out (gh CLI if available, else the REST API with GITHUB_TOKEN)."""
    tag = TAG_B1 if name.startswith("final_b1") else TAG
    gh = gh_exe()
    if gh:
        r = subprocess.run([gh, "release", "download", tag, "--repo", REPO, "--pattern", name,
                            "--dir", str(out.parent), "--clobber"], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"gh release download failed: {r.stderr.strip()}")
        (out.parent / name).replace(out)
        return
    token = os.environ.get("GITHUB_TOKEN")
    hdr = {"Accept": "application/vnd.github+json", "User-Agent": "download-models"}
    if token:
        hdr["Authorization"] = f"Bearer {token}"
    rel = json.load(urllib.request.urlopen(urllib.request.Request(
        f"https://api.github.com/repos/{REPO}/releases/tags/{tag}", headers=hdr)))
    asset = next((a for a in rel["assets"] if a["name"] == name), None)
    if asset is None:
        raise RuntimeError(f"{name} is not an asset of {REPO} {tag}")
    req = urllib.request.Request(asset["url"], headers={**hdr, "Accept": "application/octet-stream"})
    with urllib.request.urlopen(req) as resp, open(out, "wb") as fh:
        shutil.copyfileobj(resp, fh)


def fetch_url(url: str, out: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "download-models"})
    with urllib.request.urlopen(req) as resp, open(out, "wb") as fh:
        shutil.copyfileobj(resp, fh)


def get(dest: Path, size: int, digest: str, fetch, verify_only: bool) -> str:
    """'ok' | 'downloaded' | 'missing' | raises on a SHA-256 mismatch."""
    if dest.exists():
        got = sha256(dest)
        if got != digest:
            raise SystemExit(f"REFUSED: {dest.relative_to(ROOT)} has SHA-256 {got}, expected {digest}. "
                             "Delete it and run again.")
        return "ok"
    if verify_only:
        return "missing"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    try:
        fetch(tmp)
        got = sha256(tmp)
        if got != digest:
            raise SystemExit(f"REFUSED: downloaded {dest.name} has SHA-256 {got}, expected {digest}; not saved.")
        if tmp.stat().st_size != size:
            raise SystemExit(f"REFUSED: downloaded {dest.name} has {tmp.stat().st_size} bytes, expected {size}.")
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink()
    return "downloaded"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true", help=f"all 12 checkpoints (default: {DEFAULT} only)")
    ap.add_argument("--model", default=DEFAULT, choices=sorted({c[0] for c in CHECKPOINTS}), help="one model")
    ap.add_argument("--verify-only", action="store_true", help="check files on disk, download nothing")
    ap.add_argument("--no-pose", action="store_true", help="skip the MediaPipe pose model")
    a = ap.parse_args()
    todo = [c for c in CHECKPOINTS if a.all or c[0] == a.model]
    missing = 0
    for folder, name, size, digest in todo:
        dest = ROOT / "results" / folder / name
        st = get(dest, size, digest, lambda out, n=name: fetch_release_asset(n, out), a.verify_only)
        missing += st == "missing"
        print(f"{st:10s} {dest.relative_to(ROOT)}  {digest[:8]}")
    if not a.no_pose:
        rel, size, digest, url = POSE
        st = get(ROOT / rel, size, digest, lambda out: fetch_url(url, out), a.verify_only)
        missing += st == "missing"
        print(f"{st:10s} {rel}  {digest[:8]}")
    if missing:
        print(f"{missing} file(s) missing" + (" (run without --verify-only to download)" if a.verify_only else ""))
        sys.exit(1)
    print("all SHA-256 match")


if __name__ == "__main__":
    main()
