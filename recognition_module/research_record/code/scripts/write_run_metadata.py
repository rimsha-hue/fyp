"""Write reproducibility metadata for a results folder (all files UTF-8).

Writes into --out:
  branch.txt, git_hash.txt (HEAD + dirty tracked files), versions.txt
  (python/torch/CUDA/cuDNN/GPU/mediapipe/numpy/opencv/sklearn),
  requirements_frozen.txt (pip freeze), split_hashes.txt (SHA-256 with
  repo-relative paths), optional launch_command.txt and a copy of the source
  config (config_<id>_source.yaml).

Example:
  python scripts/write_run_metadata.py --out results/stage_0_original \
      --config configs/3001.yaml --launch-command-file cmd.txt \
      --hash data/npy_dataset/original/gym-xsub/train_label.pkl ...
"""
import argparse
import hashlib
import platform
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def run(cmd):
    return subprocess.run(cmd, cwd=REPO, capture_output=True, text=True,
                          encoding="utf-8").stdout.rstrip()


def write(path, text):
    path.write_text(text.rstrip("\n") + "\n", encoding="utf-8", newline="\n")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def versions():
    lines = [f"python {platform.python_version()} ({sys.executable})",
             f"platform {platform.platform()}"]
    try:
        import torch
        lines.append(f"torch {torch.__version__}")
        lines.append(f"torch.version.cuda {torch.version.cuda}")
        lines.append(f"cudnn {torch.backends.cudnn.version()}")
        if torch.cuda.is_available():
            lines.append(f"gpu {torch.cuda.get_device_name(0)}")
    except ImportError:
        lines.append("torch not installed")
    for mod, attr in [("mediapipe", "__version__"), ("numpy", "__version__"),
                      ("cv2", "__version__"), ("sklearn", "__version__"),
                      ("yaml", "__version__"), ("scipy", "__version__")]:
        try:
            m = __import__(mod)
            lines.append(f"{mod} {getattr(m, attr, '?')}")
        except ImportError:
            lines.append(f"{mod} not installed")
    smi = shutil.which("nvidia-smi")
    if smi:
        out = run([smi, "--query-gpu=name,driver_version,memory.total",
                   "--format=csv,noheader"])
        lines.append(f"nvidia-smi {out}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", help="source config yaml to copy")
    ap.add_argument("--launch-command-file",
                    help="text file holding the exact launch command")
    ap.add_argument("--hash", nargs="*", default=[],
                    help="files to SHA-256 (split/label/data files)")
    args = ap.parse_args()

    out = (REPO / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    write(out / "branch.txt", run(["git", "branch", "--show-current"]))
    dirty = run(["git", "status", "--porcelain", "--untracked-files=no"])
    write(out / "git_hash.txt",
          run(["git", "rev-parse", "HEAD"]) +
          "\n\n# tracked files modified in the working copy at write time:\n" +
          (dirty or "(none)"))
    write(out / "versions.txt", versions())
    write(out / "requirements_frozen.txt",
          run([sys.executable, "-m", "pip", "freeze"]))

    if args.hash:
        rows = ["sha256  path  bytes"]
        for p in args.hash:
            fp = (REPO / p).resolve()
            rows.append(f"{sha256(fp)}  {fp.relative_to(REPO).as_posix()}  "
                        f"{fp.stat().st_size}")
        write(out / "split_hashes.txt", "\n".join(rows))

    if args.config:
        src = REPO / args.config
        shutil.copyfile(src, out / f"config_{src.stem}_source.yaml")

    if args.launch_command_file:
        write(out / "launch_command.txt",
              Path(args.launch_command_file).read_text(encoding="utf-8"))

    print(f"metadata written to {out}")


if __name__ == "__main__":
    main()
