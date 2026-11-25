"""Stage 9: the single test evaluation of the 5 frozen arms (plan: results/stage_9_test/TEST_PLAN.md).

  python scripts/eval_test_final.py --check --device cuda:0
      steps 0-1 only: pre-checks + dev rebuild checks. Never opens or reads the test set.
  python scripts/eval_test_final.py --run --approved-by "<who, when>" --device cuda:0
      steps 0-5 in ONE process: pre-checks, dev checks (the test steps refuse to start unless every
      check passed in this same process), one TestSetGuard opening, test inputs, predictions of all
      5 arms with options (a) and (d), scoring, camera-view breakdown, error overlap, access log.

Arms and checkpoints (SHA-256 checked against CKPT and the arm's README before anything runs):
  efficientgcn results/final_a2, ctrgcn results/final_ctrgcn, stgcn results/final_stgcn,
  original results/final_original, vjepa2 results/final_vjepa2 (probe; HF encoder pinned).
Options, as on dev (scripts/eval_models.py):
  a = each seed alone (window arms: stride-15 windows, clip = mean of window logits; original: one
      whole-clip input; vjepa2: mean of the 3 views); metric = mean of the two seeds.
  d = 2-seed ensemble of logits (window arms: stride-1 windows + mirror; original: plain + mirrored
      clip; vjepa2: 3 views + flipped input).
Bootstrap: 2,000 resamples over clips, seed 0 (plan). No model or setting changes after the results.
"""
import argparse
import datetime as dt
import hashlib
import json
import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import confusion_matrix, f1_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
from compare_sgkf import macro_f1  # noqa: E402
from eval_tta import window_logits  # noqa: E402
from src import model as models  # noqa: E402
from src.research import models as research_models  # noqa: E402
from src.research.dataset_v2 import DataConfig, WindowDataset, load_or_build  # noqa: E402
from src.research.metrics import aggregate_clips  # noqa: E402
from src.research.preprocess import PreprocessConfig  # noqa: E402
from src.research.skeleton_layout import body_graph  # noqa: E402
from src.research.split import TestSetGuard, split_test_sha256  # noqa: E402

D = REPO / "results/stage_6_sgkf_split"
SPLIT = D / "split_dev_sgkf_v3_no_instagram.json"
MANIFEST = D / "manifest_dev_v3.csv"
OUT = REPO / "results/stage_9_test"
WORK = REPO / "workdir/research/s9_test"
TEST_SHA = "9c5a19765c88064f18c09750418cc61fcd1184f578f5a5f66b2f24d637330790"
CACHE_KEY = "b2061fd1bf37"                    # training cache of the 3 window arms (skeletons_v2_dev_v3)
TEST_SKEL = "data/processed/skeletons_v2"     # holds the test clips (the dev-only folder has none)
ARMS = ["efficientgcn", "ctrgcn", "stgcn", "original", "vjepa2"]
WINDOW_ARMS = ["efficientgcn", "ctrgcn", "stgcn"]
TRAIN_STRIDE, DENSE = 15, 1
N_BOOT = 2000
CODE = ["scripts/eval_test_final.py", "scripts/vjepa2_features.py", "scripts/train_vjepa2_probe.py",
        "scripts/train_original_sgkf.py", "scripts/eval_tta.py", "scripts/compare_sgkf.py",
        "src/research/vjepa2/data.py", "src/research/dataset_v2.py"]
DIR = {"efficientgcn": "results/final_a2", "ctrgcn": "results/final_ctrgcn", "stgcn": "results/final_stgcn",
       "original": "results/final_original", "vjepa2": "results/final_vjepa2"}
FILE = {"efficientgcn": "final_a2_s{s}_last.pt", "ctrgcn": "final_ctrgcn_s{s}_last.pt",
        "stgcn": "final_stgcn_s{s}_last.pt", "original": "final_original_s{s}_last.pt",
        "vjepa2": "final_vjepa2_s{s}_last.pt"}
CKPT = {
    ("efficientgcn", 0): "4bd0704b722c6a68edb150e9dcac0545a2960794b16e186fba0f88c69762e85b",
    ("efficientgcn", 1): "6aa30435251f38bac7281b4526297d6ebddf9dded533b461c1f0e41132609b88",
    ("ctrgcn", 0): "295a937401261be1b2f5def440a8ad87467c86d7ba2d3061fff585be324ae3b2",
    ("ctrgcn", 1): "a57d79f48e2ad3e5497c0b4d02b56fed4e7227eda5860f82a8d0804d859ae9b6",
    ("stgcn", 0): "4a109063e95ee2add39dba7bb6a556ec2b143d0cad9cefa4a01d4cd03e7e26ce",
    ("stgcn", 1): "a695adedbc52eb52f8d73d8dbd25b15875dd7112b232513462654906310d2be0",
    ("original", 0): "848fb0289e89ff05a3888d05f58e98cd88055f52040774c5a784091c6d2e3f26",
    ("original", 1): "2fb5367418f474bc7d10aafe565ea3ce8bd585bdff2d78350c5f9fcb45806a17",
    ("vjepa2", 0): "cf3cc0dc7f58146762b6824e84309db596ddd1386b78c7fee15f3f12dc22761e",
    ("vjepa2", 1): "89c00f9652c9c06974feb750e0f7b696129b54f5b31ccd852c49bcf5eb0fa615",
}
DEV_SUMMARIES = {"efficientgcn": "results/stage_7_model_comparison/summary.json",
                 "ctrgcn": "results/stage_7_model_comparison/summary.json",
                 "stgcn": "results/stage_7_model_comparison/summary.json",
                 "original": "results/stage_7_model_comparison/summary.json",
                 "vjepa2": "results/stage_8_video/summary.json"}


def sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def ckpt_path(arm, s) -> Path:
    return REPO / DIR[arm] / FILE[arm].format(s=s)


def run_config(arm, s) -> dict:
    return json.loads((REPO / DIR[arm] / f"run_config_s{s}.json").read_text(encoding="utf-8"))


def same_array(a, b) -> bool:
    """Exact equality; NaN == NaN only for float arrays (cache files also hold non-numeric arrays)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(np.array_equal(a, b, equal_nan=np.issubdtype(a.dtype, np.floating)))


def is_youtube(name: str) -> bool:
    return name.split("/")[1].startswith("new_")


def dev_list(split) -> list:
    dev = sorted({n for f in split["folds"] for n in f["val"]})
    assert len(dev) == 328 and not set(dev) & set(split["test"])
    return dev


def dev_sample(dev, man, per_class):
    """Deterministic dev sample: per class, clips at evenly spaced positions of the sorted list."""
    cls = dict(zip(man["name"], man["class"]))
    out = []
    for c in sorted({cls[n] for n in dev}):
        names = sorted(n for n in dev if cls[n] == c)
        idx = np.linspace(0, len(names) - 1, per_class).round().astype(int)
        out += [names[i] for i in sorted(set(idx))]
    return out


# ------------------------------------------------------------------------------------- option logic
def option_a(plain_by_seed):
    """{seed: (N, C) clip logits} -> {seed: argmax} (each seed alone)."""
    return {s: L.argmax(1) for s, L in plain_by_seed.items()}


def option_d(plain_by_seed, mirror_by_seed):
    """Mean over seeds of (plain + mirror) / 2, the order eval_tta.option_logits uses."""
    L = sum((plain_by_seed[s] + mirror_by_seed[s]) / 2 for s in (0, 1)) / 2
    return L.argmax(1), L


# ------------------------------------------------------------------------------------------ models
def window_net(arm, s, device):
    rc = run_config(arm, s)
    a = rc["args"]
    assert rc["cache_key"] == CACHE_KEY and a["seed"] == s and a["all_dev"] and a["win"] == 60, (arm, s)
    g = body_graph(include_head=True, include_hands=a["hands"])
    if rc.get("model", "efficientgcn") == "efficientgcn":
        cfg = yaml.safe_load(open(REPO / a["config"], encoding="utf-8"))
        net = models.create(cfg["model_type"], **cfg["model_args"], data_shape=[3, 4, a["win"], g.num_node, 1],
                            num_class=len(rc["classes"]), A=torch.Tensor(g.A), parts=g.parts)
    else:
        net = research_models.create(rc["model"], len(rc["classes"]), g)
    net.load_state_dict(torch.load(ckpt_path(arm, s), map_location="cpu"))
    return net.to(device).eval(), rc, g


def window_dcfg(rc, root):
    a = rc["args"]
    return DataConfig(root, a["source"], a["quality_gate"], a["selection"],
                      PreprocessConfig(include_hands=a["hands"], smoothing=a["smoothing"], max_gap=a["max_gap"],
                                       target_fps=a["fps"]),
                      vis_threshold=rc["data_config"].get("vis_threshold", 0.0),
                      vis_scope=rc["data_config"].get("vis_scope", "lower"))


def original_net(s, device):
    from src.dataset.graphs import Graph
    rc = run_config("original", s)
    assert rc["fold"] == "all-dev" and rc["seed"] == s
    cfg, graph = rc["config"], Graph("gym-xsub")
    net = models.create(cfg["model_type"], **cfg["model_args"], data_shape=rc["data_shape"],
                        num_class=len(rc["classes"]), A=torch.Tensor(graph.A), parts=graph.parts)
    net.load_state_dict(torch.load(ckpt_path("original", s), map_location="cpu"))
    return net.to(device).eval(), rc, graph


def vjepa2_probe(s, device):
    from src.research.vjepa2.probe import AttentiveClassifier
    rc = run_config("vjepa2", s)
    assert rc["fold"] == "all-dev" and rc["seed"] == s
    r = rc["recipe"]
    p = AttentiveClassifier(embed_dim=1024, num_heads=r["num_heads"], depth=r["num_probe_blocks"],
                            num_classes=len(rc["classes"]), use_activation_checkpointing=True)
    p.load_state_dict(torch.load(ckpt_path("vjepa2", s), map_location="cpu"))
    return p.to(device).eval(), rc


# -------------------------------------------------------------------------------------- arm inputs
def window_clip_logits(net, layout, clips, names, labels_of, stride, device):
    ds = WindowDataset(clips=clips, names=names, labels=labels_of, layout=layout, win=60, stride=stride,
                       max_windows=None, train=False)
    assert not ds.dropped_clips, ds.dropped_clips
    plain, mirr = window_logits(net, ds, layout, device)
    wclip = np.array([ds.names[ci] for ci, _ in ds.items])
    ids, cp = aggregate_clips(plain, wclip)
    ids2, cm = aggregate_clips(mirr, wclip)
    assert list(ids) == list(ids2)
    order = [list(ids).index(n) for n in names]
    return {"plain": cp[order], "mirror": cm[order], "win_clip": wclip, "win_label": np.asarray(ds.labels),
            "win_plain": plain, "win_mirror": mirr}


def original_inputs(names, rel_root, data_dir, labels):
    """Ali's eval tensors for `names` (relative.npy under rel_root), plain + mirrored (as write_fold)."""
    from src.reader.gym_reader import Gym_Reader
    from train_original_sgkf import MAX_FRAME, mirror_clip
    loader = SimpleNamespace(max_frame=MAX_FRAME)
    data_dir.mkdir(parents=True, exist_ok=True)
    data, lens = [], []
    for n in names:
        x, seq_len, _ = Gym_Reader._load_clip(loader, str(rel_root / n / "relative.npy"))
        data.append(x)
        lens.append(seq_len)
    arr = np.stack(data)
    np.save(data_dir / "eval_data.npy", arr)
    np.save(data_dir / "eval_mirror_data.npy", np.stack([mirror_clip(x) for x in arr]))
    with open(data_dir / "eval_label.pkl", "wb") as f:
        pickle.dump((list(names), list(labels), lens), f)
    return arr


def original_logits(net, rc, graph, data_dir, device):
    from src.dataset.feeder_gym import Feeder_Gym
    from train_original_sgkf import predict
    ga = rc["config"]["dataset_args"]["gym"]
    out = {}
    for k, f in (("plain", "eval_data.npy"), ("mirror", "eval_mirror_data.npy")):
        feed = Feeder_Gym(str(data_dir / f), str(data_dir / "eval_label.pkl"), inputs=ga["inputs"],
                          num_frame=ga["num_frame"], connect_joint=graph.connect_joint)
        out[k] = predict(net, feed, device)
    return out


def vjepa2_extract(names, sources, feats, encoder, device, skel_root, log):
    """Eval features (2 flip, 2 seg, 3 views, 2048, 1024) for each clip with a source -> feats/eval/."""
    from train_vjepa2_probe import key
    from vjepa2_features import SEGMENTS, VIEWS, encode, eval_clip
    (feats / "eval").mkdir(parents=True, exist_ok=True)
    for i, n in enumerate(names):
        x, _ = eval_clip(n, sources[n], skel_root)
        f = encode(encoder, x, device).reshape(2, SEGMENTS, VIEWS, -1, 1024)
        np.save(feats / "eval" / f"{key(n)}.npy", f.numpy())
        if (i + 1) % 10 == 0 or i + 1 == len(names):
            log(f"  vjepa2 features {i + 1}/{len(names)}")


# -------------------------------------------------------------------------------------- pre-checks
def prechecks(log, run_pytest=True):
    res = {}
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    res["test_hash"] = split_test_sha256(split)[:8]
    assert split_test_sha256(split) == split["test_sha256"] == TEST_SHA, "test hash changed"
    ck = {}
    for arm in ARMS:
        readme = (REPO / DIR[arm] / "README.md").read_text(encoding="utf-8")
        for s in (0, 1):
            h = sha256(ckpt_path(arm, s))
            assert h == CKPT[(arm, s)] and h in readme, f"checkpoint SHA-256 mismatch: {arm} s{s}"
            ck[f"{arm}_s{s}"] = h
    res["checkpoints"] = ck
    res["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                                     text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", *CODE], cwd=REPO, capture_output=True,
                           text=True).stdout.strip()
    res["code_uncommitted"] = dirty.splitlines()
    res["code_sha256"] = {c: sha256(REPO / c) for c in CODE}
    if run_pytest:
        p = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"], cwd=REPO, capture_output=True,
                           text=True)
        res["pytest"] = (p.stdout.strip().splitlines() or [""])[-1]
        assert p.returncode == 0, "pytest failed"
    log(f"pre-checks: hash {res['test_hash']}, 10 checkpoints OK, HEAD {res['git_head'][:7]}, "
        f"uncommitted code {res['code_uncommitted'] or 'none'}, pytest {res.get('pytest')}")
    return res


# -------------------------------------------------------------------------------- dev rebuild check
def dev_checks(device, stamp, log):
    """Step 1 (dev clips only). Returns {check: {...,'pass': bool}}."""
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    man = pd.read_csv(MANIFEST, dtype={"subject_id": str}).drop_duplicates("name")
    # only the 291 original dev clips: the 37 YouTube dev clips (new_*) are not in skeletons_v2 and have no
    # video file, and no test clip is a YouTube clip (asserted), so they cannot exercise the test path
    dev = [n for n in dev_list(split) if not is_youtube(n)]
    assert len(dev) == 291 and not any(is_youtube(n) for n in split["test"])
    fps_of = dict(zip(man["name"], man["effective_fps"]))
    tmp = WORK / f"devcheck_{stamp}"
    out = {}

    # (1) window arms: rebuild from skeletons_v2 into a fresh cache == training cache
    rc = run_config("efficientgcn", 0)
    assert all(run_config(a, s)["cache_key"] == CACHE_KEY for a in WINDOW_ARMS for s in (0, 1))
    sample = dev_sample(dev, man, 2)
    dtest = window_dcfg(rc, TEST_SKEL)
    fresh = load_or_build(sample, fps_of, dtest, REPO, tmp / "cache", log=lambda *x: None)
    train_cache = REPO / rc["args"]["cache_root"] / CACHE_KEY
    bad = []
    for n in sample:
        z = np.load(train_cache / (n.replace("/", "__") + ".npz"))
        if set(z.files) != set(fresh[n]) or not all(same_array(z[k], fresh[n][k]) for k in z.files):
            bad.append(n)
    out["window_cache"] = {"clips": len(sample), "identical": len(sample) - len(bad), "different": bad,
                           "test_cache_key": dtest.key(), "pass": not bad}
    log(f"dev check window arms: {len(sample) - len(bad)}/{len(sample)} identical to cache {CACHE_KEY}")

    # (2) original: relative coords rebuilt from skeletons_v2 == skeletons_rel_a2, and the same tensors
    from src.pipeline.make_relative_coords import process_video
    from train_original_sgkf import REL
    bad = []
    for n in sample:
        process_video(REPO / TEST_SKEL / n, tmp / "rel" / n, align_shoulders=False, skip_existing=False)
        if not same_array(np.load(REL / n / "relative.npy"), np.load(tmp / "rel" / n / "relative.npy")):
            bad.append(n)
    a_new = original_inputs(sample, tmp / "rel", tmp / "orig_new", [0] * len(sample))
    a_old = original_inputs(sample, REL, tmp / "orig_old", [0] * len(sample))
    same_t = same_array(a_new, a_old)
    out["original_rel"] = {"clips": len(sample), "identical": len(sample) - len(bad), "different": bad,
                           "tensors_identical": same_t, "pass": not bad and same_t}
    log(f"dev check original: {len(sample) - len(bad)}/{len(sample)} relative.npy identical, "
        f"tensors identical {same_t}")

    # (3) vjepa2: eval-only feature path on 10 dev clips vs the Stage 8 cache; same probe predictions
    from src.research.vjepa2.data import clip_sources
    from src.research.vjepa2.probe import AttentiveClassifier
    from train_vjepa2_probe import FEATS, key, predict
    from vjepa2_features import load_encoder
    vs = dev_sample(dev, man, 1)
    enc = load_encoder(device)
    srcs = clip_sources(REPO, vs, man)
    vjepa2_extract(vs, srcs, tmp / "vjepa2", enc, device, "data/processed/skeletons_v2_dev_v3", log)
    del enc
    torch.cuda.empty_cache() if device.type == "cuda" else None
    diffs = {n: float(np.abs(np.load(FEATS / "eval" / f"{key(n)}.npy").astype(np.float32)
                             - np.load(tmp / "vjepa2" / "eval" / f"{key(n)}.npy").astype(np.float32)).max())
             for n in vs}
    probe = AttentiveClassifier(embed_dim=1024, num_heads=16, depth=4, num_classes=10,
                                use_activation_checkpointing=True)
    probe.load_state_dict(torch.load(REPO / "workdir/research/s8_vjepa2_s0_f0/last.pt", map_location="cpu"))
    probe = probe.to(device).eval()
    p0, m0 = predict(probe, vs, FEATS, device)
    p1, m1 = predict(probe, vs, tmp / "vjepa2", device)
    same_pred = bool((p0.argmax(-1) == p1.argmax(-1)).all() and (m0.argmax(-1) == m1.argmax(-1)).all())
    mx = max(diffs.values())
    out["vjepa2_features"] = {"clips": len(vs), "max_abs_diff": mx, "per_clip_max_abs_diff": diffs,
                              "max_logit_diff": float(max(np.abs(p0 - p1).max(), np.abs(m0 - m1).max())),
                              "same_predictions_s8_s0_f0": same_pred,
                              "sources": {n: srcs[n].get("verified", srcs[n]["kind"]) for n in vs},
                              "pass": mx <= 1e-2 and same_pred}
    log(f"dev check vjepa2: max |diff| {mx:.2e} over {len(vs)} clips, same predictions {same_pred}")

    # (4) re-score the existing dev predictions = the committed Stage 7/8 numbers
    rs = tmp / "dev_rescore"
    p = subprocess.run([sys.executable, "scripts/eval_models.py", "--arms", *ARMS, "--out",
                        str(rs.relative_to(REPO)), "--device", str(device)], cwd=REPO, capture_output=True,
                       text=True)
    rows, ok = [], p.returncode == 0
    if ok:
        new = {(r["arm"], r["option"]): r for r in json.loads((rs / "summary.json").read_text(encoding="utf-8"))}
        for arm in ARMS:
            old = {(r["arm"], r["option"]): r for r in
                   json.loads((REPO / DEV_SUMMARIES[arm]).read_text(encoding="utf-8"))}
            for opt in ("a", "d"):
                o, n_ = old[(arm, opt)], new[(arm, opt)]
                same = o["macro_f1"] == n_["macro_f1"] and o["top1"] == n_["top1"]
                rows.append({"arm": arm, "option": opt, "committed": o["macro_f1"], "rescored": n_["macro_f1"],
                             "same": same})
                ok &= same
    out["dev_rescore"] = {"rows": rows, "returncode": p.returncode,
                          "stderr_tail": p.stderr.strip().splitlines()[-3:], "pass": bool(ok)}
    log(f"dev check re-score: {'all equal' if ok else 'MISMATCH'} "
        + ", ".join(f"{r['arm']} {r['option']} {r['rescored']}" for r in rows))
    out["all_pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    return out


# ------------------------------------------------------------------------------------------ scoring
def paired_ci(truth, p, ref, boot):
    d = [np.mean([macro_f1(truth[i], p[s][i]) for s in p]) - np.mean([macro_f1(truth[i], ref[s][i]) for s in ref])
         for i in boot]
    return [round(float(np.percentile(d, q)), 4) for q in (2.5, 97.5)]


def boot_ci(truth, pred, boot):
    v = [macro_f1(truth[i], pred[i]) for i in boot]
    return [round(float(np.percentile(v, q)), 4) for q in (2.5, 97.5)]


def score(names, truth, preds, win_preds, classes, dev, out):
    """preds[arm][opt] = {seed: array of class names}; win_preds[arm][opt] = (true, pred) windows."""
    rng = np.random.default_rng(0)
    boot = [rng.integers(0, len(names), len(names)) for _ in range(N_BOOT)]
    rows, pcf = [], {}
    nd = truth != "deadlift"
    for arm in ARMS:
        for opt in ("a", "d"):
            p = preds[arm][opt]
            row = {"arm": arm, "option": opt}
            for s, v in p.items():
                row[f"macro_f1_{s}"] = round(macro_f1(truth, v), 4)
                row[f"ci95_{s}"] = boot_ci(truth, v, boot)
            row["macro_f1"] = round(float(np.mean([macro_f1(truth, v) for v in p.values()])), 4)
            row["top1"] = round(float(np.mean([(v == truth).mean() for v in p.values()])), 4)
            row["dev_macro_f1"] = dev[(arm, opt)]["macro_f1"]
            row["dev_top1"] = dev[(arm, opt)]["top1"]
            row["test_minus_dev"] = round(row["macro_f1"] - row["dev_macro_f1"], 4)
            if arm != "efficientgcn":
                ref = preds["efficientgcn"][opt]
                row["diff_vs_efficientgcn"] = round(row["macro_f1"] - float(np.mean(
                    [macro_f1(truth, v) for v in ref.values()])), 4)
                row["diff_ci95"] = paired_ci(truth, p, ref, boot)
            if opt == "a":
                ref = preds["efficientgcn"]["d"]
                row["diff_vs_efficientgcn_d"] = round(row["macro_f1"] - macro_f1(truth, ref["ens"]), 4)
                row["diff_vs_efficientgcn_d_ci95"] = paired_ci(truth, p, ref, boot)
            row["deadlift_fp_clips_pct"] = round(100 * float(np.mean([(v[nd] == "deadlift").mean()
                                                                       for v in p.values()])), 2)
            if arm in win_preds:
                wt, wp = win_preds[arm][opt]
                row["deadlift_fp_windows_pct"] = round(100 * float((wp[wt != "deadlift"] == "deadlift").mean()), 2)
            row["errors_per_seed"] = round(float(np.mean([(v != truth).sum() for v in p.values()])), 1)
            pcf[f"{arm}_{opt}"] = np.mean([f1_score(truth, v, labels=classes, average=None, zero_division=0)
                                           for v in p.values()], axis=0)
            allp = np.concatenate(list(p.values()))
            pd.DataFrame(confusion_matrix(np.tile(truth, len(p)), allp, labels=classes), index=classes,
                         columns=classes).to_csv(out / f"confusion_{arm}_{opt}.csv")
            rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary.csv", index=False)
    (out / "summary.json").write_text(summ.to_json(orient="records", indent=2), encoding="utf-8")
    pd.DataFrame(pcf, index=classes).round(3).to_csv(out / "per_class_f1.csv")
    return summ


def breakdowns(names, truth, preds, views, out):
    rows = []
    for arm in ARMS:
        pr = preds[arm]["d"]["ens"]
        for v in sorted(set(views)):
            m = views == v
            rows.append({"arm": arm, "camera_view": v, "clips": int(m.sum()),
                         "acc": round(float((pr[m] == truth[m]).mean()), 4),
                         "macro_f1": round(macro_f1(truth[m], pr[m]), 4), "errors": int((pr[m] != truth[m]).sum())})
    cv = pd.DataFrame(rows)
    cv.to_csv(out / "camera_view_d.csv", index=False)
    wrong = {arm: set(np.array(names)[preds[arm]["d"]["ens"] != truth]) for arm in ARMS}
    ov = pd.DataFrame([[len(wrong[a] & wrong[b]) for b in ARMS] for a in ARMS], index=ARMS, columns=ARMS)
    ov.to_csv(out / "error_overlap_d.csv")
    pd.DataFrame([{"clip": n, "true": t, "camera_view": v,
                   **{arm: preds[arm]["d"]["ens"][i] for arm in ARMS}}
                  for i, (n, t, v) in enumerate(zip(names, truth, views))
                  if any(preds[arm]["d"]["ens"][i] != t for arm in ARMS)]).to_csv(out / "errors_d.csv", index=False)
    return cv, ov


# ---------------------------------------------------------------------------------------------- run
def run_test(a, pre, checks, device, stamp, log):
    assert checks["all_pass"], "dev checks failed: the test set is not opened"
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    man = pd.read_csv(MANIFEST, dtype={"subject_id": str}).drop_duplicates("name")
    fps_of = dict(zip(man["name"], man["effective_fps"]))
    work = WORK / f"run_{stamp}"
    # everything that does not need the test set is loaded BEFORE the opening
    nets = {arm: {s: window_net(arm, s, device) for s in (0, 1)} for arm in WINDOW_ARMS}
    onets = {s: original_net(s, device) for s in (0, 1)}
    probes = {s: vjepa2_probe(s, device) for s in (0, 1)}
    classes = run_config("efficientgcn", 0)["classes"]
    for arm in ARMS:
        for s in (0, 1):
            c = (nets[arm][s][1] if arm in WINDOW_ARMS else onets[s][1] if arm == "original" else probes[s][1])
            assert c["classes"] == classes, (arm, s)
    from vjepa2_features import load_encoder
    encoder = load_encoder(device)
    log_md = OUT / "test_access_log.md"
    started = dt.datetime.now().isoformat(timespec="seconds")
    run_id = f"stage9_final_5arms_{stamp}"
    purpose = (f"single final test evaluation of the 5 frozen arms (efficientgcn, ctrgcn, stgcn, original, "
               f"vjepa2), options a and d; approved by {a.approved_by}")
    log_md.write_text(access_log_head(a, pre, checks, run_id, purpose, started), encoding="utf-8")

    # ---- the one opening
    names = sorted(TestSetGuard(SPLIT).open(run_id=run_id, purpose=purpose))
    log(f"TEST SET OPENED ({len(names)} clips) run_id {run_id}")
    assert len(names) == 68 and split_test_sha256(split) == TEST_SHA
    cls = dict(zip(man["name"], man["class"]))
    views = np.array([dict(zip(man["name"], man["camera_view"]))[n] for n in names])
    truth = np.array([cls[n] for n in names])
    labels_of = {n: classes.index(cls[n]) for n in names}
    preds, win_preds, logits = {}, {}, {}

    # window arms
    dtest = window_dcfg(run_config("efficientgcn", 0), TEST_SKEL)
    clips = load_or_build(names, fps_of, dtest, REPO, work / "cache", log=lambda *x: None)
    for arm in WINDOW_ARMS:
        r = {(s, st): window_clip_logits(nets[arm][s][0], nets[arm][s][2].layout, clips, names, labels_of, st, device)
             for s in (0, 1) for st in (TRAIN_STRIDE, DENSE)}
        pa = option_a({s: r[(s, TRAIN_STRIDE)]["plain"] for s in (0, 1)})
        pdd, Ld = option_d({s: r[(s, DENSE)]["plain"] for s in (0, 1)}, {s: r[(s, DENSE)]["mirror"] for s in (0, 1)})
        preds[arm] = {"a": {s: np.array(classes)[v] for s, v in pa.items()}, "d": {"ens": np.array(classes)[pdd]}}
        wl = {s: r[(s, TRAIN_STRIDE)] for s in (0, 1)}
        wd = r[(0, DENSE)]
        assert all(np.array_equal(wd["win_clip"], r[(1, DENSE)]["win_clip"]) for _ in [0])
        Lw = sum((r[(s, DENSE)]["win_plain"] + r[(s, DENSE)]["win_mirror"]) / 2 for s in (0, 1)) / 2
        win_preds[arm] = {
            "a": (np.concatenate([np.array(classes)[wl[s]["win_label"]] for s in (0, 1)]),
                  np.concatenate([np.array(classes)[wl[s]["win_plain"].argmax(1)] for s in (0, 1)])),
            "d": (np.array(classes)[wd["win_label"]], np.array(classes)[Lw.argmax(1)])}
        logits[arm] = {f"s{s}_stride{st}_{k}": r[(s, st)][k] for s in (0, 1) for st in (TRAIN_STRIDE, DENSE)
                       for k in ("plain", "mirror")}
        logits[arm]["d"] = Ld
        log(f"  {arm}: done")

    # original
    from src.pipeline.make_relative_coords import process_video
    for n in names:
        process_video(REPO / TEST_SKEL / n, work / "rel" / n, align_shoulders=False, skip_existing=False)
    original_inputs(names, work / "rel", work / "orig_data", [labels_of[n] for n in names])
    o = {s: original_logits(onets[s][0], onets[s][1], onets[s][2], work / "orig_data", device) for s in (0, 1)}
    pa = option_a({s: o[s]["plain"] for s in (0, 1)})
    pdd, Ld = option_d({s: o[s]["plain"] for s in (0, 1)}, {s: o[s]["mirror"] for s in (0, 1)})
    preds["original"] = {"a": {s: np.array(classes)[v] for s, v in pa.items()}, "d": {"ens": np.array(classes)[pdd]}}
    logits["original"] = {f"s{s}_{k}": o[s][k] for s in (0, 1) for k in ("plain", "mirror")} | {"d": Ld}
    log("  original: done")

    # vjepa2: sources (SHA-256 or name + frames), missing / mismatching clips count as errors
    from src.research.vjepa2.data import clip_sources
    from train_vjepa2_probe import predict
    sources, problems = {}, {}
    for n in names:
        try:
            sources.update(clip_sources(REPO, [n], man))
        except Exception as e:                       # noqa: BLE001
            problems[n] = f"{type(e).__name__}: {e}"
    ok_names = []
    for n in sources:
        try:
            vjepa2_extract([n], sources, work / "vjepa2", encoder, device, TEST_SKEL, lambda *x: None)
            ok_names.append(n)
        except Exception as e:                       # noqa: BLE001
            problems[n] = f"{type(e).__name__}: {e}"
    log(f"  vjepa2 features: {len(ok_names)}/{len(names)} clips; problems {problems or 'none'}")
    C = len(classes)
    v = {}
    for s in (0, 1):
        pl, mi = predict(probes[s][0], ok_names, work / "vjepa2", device) if ok_names else (None, None)
        P = np.full((len(names), 3, C), np.nan)
        M = np.full((len(names), 3, C), np.nan)
        for j, n in enumerate(ok_names):
            P[names.index(n)], M[names.index(n)] = pl[j], mi[j]
        v[s] = {"plain": P.mean(1), "mirror": M.mean(1), "plain_views": P, "mirror_views": M}
    pa = option_a({s: np.nan_to_num(v[s]["plain"], nan=-np.inf) for s in (0, 1)})
    pdd, Ld = option_d({s: v[s]["plain"] for s in (0, 1)}, {s: v[s]["mirror"] for s in (0, 1)})
    miss = np.array([n not in ok_names for n in names])
    lab = np.array(classes + ["missing_video"])

    def name_of(idx):
        out = lab[idx].copy()
        out[miss] = "missing_video"                  # counted as an error, never dropped
        return out
    preds["vjepa2"] = {"a": {s: name_of(pa[s]) for s in (0, 1)}, "d": {"ens": name_of(pdd)}}
    logits["vjepa2"] = {f"s{s}_{k}": v[s][k] for s in (0, 1) for k in ("plain_views", "mirror_views")} | {"d": Ld}
    log("  vjepa2: done")

    # scoring + outputs
    dev = {}
    for arm in ARMS:
        for r in json.loads((REPO / DEV_SUMMARIES[arm]).read_text(encoding="utf-8")):
            if r["arm"] == arm:
                dev[(arm, r["option"])] = r
    summ = score(names, truth, preds, win_preds, classes, dev, OUT)
    cv, ov = breakdowns(names, truth, preds, views, OUT)
    pd.concat([pd.DataFrame({"arm": arm, "option": opt, "seed": s, "clip": names, "true": truth, "pred": p,
                             "camera_view": views})
               for arm in ARMS for opt in ("a", "d") for s, p in preds[arm][opt].items()]).to_csv(
        OUT / "predictions_clips.csv", index=False)
    for arm in ARMS:
        np.savez(OUT / f"test_logits_{arm}.npz", clip=np.array(names), true=truth, classes=np.array(classes),
                 **logits[arm])
    ended = dt.datetime.now().isoformat(timespec="seconds")
    files = sorted(p for p in OUT.iterdir() if p.is_file() and p.name not in ("test_access_log.md", "README.md",
                                                                              "TEST_PLAN.md"))
    with open(log_md, "a", encoding="utf-8") as f:
        f.write(access_log_tail(ended, names, problems, files))
    pd.set_option("display.width", 250)
    log(summ.to_string(index=False))
    log(cv.to_string(index=False))
    log(ov.to_string())
    return summ


def access_log_head(a, pre, checks, run_id, purpose, started):
    ck = "\n".join(f"| {k} | `{v}` |" for k, v in pre["checkpoints"].items())
    dc = "\n".join(f"| {k} | {'PASS' if v['pass'] else 'FAIL'} |" for k, v in checks.items() if isinstance(v, dict))
    return f"""# Stage 9 test-access log

- Approved by: {a.approved_by}
- Run id (TestSetGuard): `{run_id}`
- Purpose (TestSetGuard): {purpose}
- Guard log: `results/stage_6_sgkf_split/split_dev_sgkf_v3_no_instagram_test_access.json`
- Started: {started}
- Command: `python scripts/eval_test_final.py --run --approved-by "{a.approved_by}" --device {a.device}`
- Git HEAD: `{pre['git_head']}`; uncommitted code files: {pre['code_uncommitted'] or 'none'}
- Test hash before opening: {pre['test_hash']} (full `{TEST_SHA}`)
- pytest: {pre.get('pytest')}
- Encoder: facebook/vjepa2-vitl-fpc64-256 @ b3c1679b7c34d3255ef3547f27c7b226aefab26f

## Checkpoints verified (SHA-256)

| Checkpoint | SHA-256 |
|---|---|
{ck}

## Dev checks (same process, before opening)

| Check | Result |
|---|---|
{dc}

"""


def access_log_tail(ended, names, problems, files):
    fl = "\n".join(f"| {p.name} | `{sha256(p)}` |" for p in files)
    return f"""## Test pass

- Test clips evaluated: {len(names)} (all 5 arms, options a and d), one opening
- V-JEPA 2 video problems: {problems or 'none'}
- Ended: {ended}
- No model, option, checkpoint or setting was changed after the test results were seen.

## Output files (SHA-256)

| File | SHA-256 |
|---|---|
{fl}
"""


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true", help="pre-checks + dev rebuild checks; never opens the test set")
    g.add_argument("--run", action="store_true", help="the single test evaluation (one opening)")
    ap.add_argument("--approved-by", default="")
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    if a.run and not a.approved_by.strip():
        raise SystemExit("--run needs --approved-by")
    torch.backends.cudnn.benchmark = False
    device = torch.device(a.device)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)

    def log(msg):
        print(msg, flush=True)
    pre = prechecks(log)
    if a.run and pre["code_uncommitted"]:
        raise SystemExit(f"commit the evaluation code first: {pre['code_uncommitted']}")
    checks = dev_checks(device, stamp, log)
    (OUT / ("dev_checks.json" if a.check else "dev_checks_run.json")).write_text(
        json.dumps({"stamp": stamp, "prechecks": pre, "checks": checks}, indent=2, default=str), encoding="utf-8")
    log(f"DEV CHECKS {'ALL PASS' if checks['all_pass'] else 'FAILED'}")
    if not checks["all_pass"]:
        raise SystemExit(1)
    if a.run:
        run_test(a, pre, checks, device, stamp, log)
        log("TEST PASS DONE")


if __name__ == "__main__":
    main()
