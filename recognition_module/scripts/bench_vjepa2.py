"""Stage 8: size, speed and memory of V-JEPA 2 ViT-L (frozen) + attentive probe on the RTX 3080
(no data read; test set not touched).

- params: encoder (the Hugging Face model's encoder; the predictor is not used and not counted), probe
  (trainable), total = encoder + probe;
- GFLOPs per 16-frame 256 px segment (encoder) and per probe call (2 segments = 4096 tokens), counted with
  torch.utils.flop_counter and reported as multiply-adds (FLOPs / 2, as bench_models.py);
- ms per clip, model forward passes only, as bench_models.py (no video decoding / resizing, just as the
  skeleton arms exclude MediaPipe):
    a = 2 segments x 3 views through the encoder + 3 probe calls;
    d = a for the plain and the flipped input (12 encoder inputs) + 2 probes x 6 calls;
  fp16 autocast as in extraction; median of 50 runs after 10 warm-up runs;
- peak GPU memory (torch.cuda.max_memory_allocated) of one (a) and one (d) clip; the probe training peak is
  read from the runs' run_config.json.

  python scripts/bench_vjepa2.py --out results/stage_8_video --device cuda:0
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from src.research.vjepa2.probe import AttentiveClassifier  # noqa: E402
from vjepa2_features import load_encoder  # noqa: E402

SEG = (16, 3, 256, 256)                                       # (T, C, H, W) for the HF model


def enc_fwd(model, x):
    return model.get_vision_features(pixel_values_videos=x)


@torch.no_grad()
def clip_pass(model, probes, x, n_inputs):
    """x: (n_inputs, T, C, H, W) = 2 segments x views (x flips); probe sees 2 segments per call."""
    with torch.autocast("cuda", dtype=torch.float16):
        h = enc_fwd(model, x)                                 # (n_inputs, 2048, 1024), segment-major
        n, t, c = h.shape
        calls = h.reshape(2, n // 2, t, c).permute(1, 0, 2, 3).reshape(n // 2, 2 * t, c)   # 2 segments per call
        return [p(calls) for p in probes]


def timed(fn, reps=50):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    t = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        t.append((time.perf_counter() - t0) * 1000)
    return float(np.median(t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    device = torch.device(a.device)
    model = load_encoder(device)
    enc = getattr(model, "encoder", model)
    enc_params = sum(p.numel() for p in enc.parameters())
    probes = [AttentiveClassifier(embed_dim=1024, num_heads=16, depth=4, num_classes=10).to(device).eval()
              for _ in range(2)]
    probe_params = sum(p.numel() for p in probes[0].parameters())
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        enc_fwd(model, torch.randn(1, *SEG, device=device))
    g_enc = fc.get_total_flops() / 2 / 1e9
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        probes[0](torch.randn(1, 4096, 1024, device=device))
    g_probe = fc.get_total_flops() / 2 / 1e9
    row = {"arm": "vjepa2", "encoder": "facebook/vjepa2-vitl-fpc64-256 (encoder only)",
           "params_encoder_frozen": enc_params, "params_probe_trainable": probe_params,
           "params_total": enc_params + probe_params, "gflops_encoder_per_segment": round(g_enc, 1),
           "gflops_probe_per_call": round(g_probe, 1),
           "gflops_per_clip_a": round(6 * g_enc + 3 * g_probe, 1),
           "gflops_per_clip_d": round(12 * g_enc + 12 * g_probe, 1)}
    xa = torch.randn(6, *SEG, device=device)
    xd = torch.randn(12, *SEG, device=device)
    row["ms_per_clip_a"] = round(timed(lambda: clip_pass(model, probes[:1], xa, 6)), 1)
    row["ms_per_clip_d"] = round(timed(lambda: clip_pass(model, probes, xd, 12)), 1)
    for k, x, p in (("a", xa, probes[:1]), ("d", xd, probes)):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        clip_pass(model, p, x, len(x))
        torch.cuda.synchronize()
        row[f"peak_gpu_mem_infer_{k}_gb"] = round(torch.cuda.max_memory_allocated(device) / 1e9, 2)
    runs = sorted((REPO / "workdir/research").glob("s8_vjepa2_s*_f*/run_config.json"))
    peaks = [json.loads(r.read_text(encoding="utf-8")).get("peak_gpu_mem_train_gb") for r in runs]
    peaks = [p for p in peaks if p]
    row["peak_gpu_mem_probe_train_gb"] = max(peaks) if peaks else None
    fi = REPO / "workdir/research/s8_vjepa2_feats/features_info.json"
    if fi.exists():
        row["peak_gpu_mem_extract_gb"] = json.loads(fi.read_text(encoding="utf-8")).get("peak_gpu_mem_gb")
    print(row, flush=True)
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench_vjepa2.json").write_text(json.dumps({"gpu": torch.cuda.get_device_name(device), "row": row},
                                                      indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
