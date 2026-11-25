"""Figures and tables for the paper and the reports, from SAVED result files only.

  python scripts/make_paper_figures.py            # writes reports/figures/*.png, *.csv, *.md

Reads (nothing else; no model, no data, no test set):
  results/stage_7_model_comparison/{summary.csv,per_class_f1.csv,bench.json}   dev, 4 skeleton models
  results/stage_8_video/{summary.csv,per_class_f1.csv,bench_vjepa2.json}       dev, V-JEPA 2
  results/stage_9_test/{summary.csv,per_class_f1.csv,camera_view_d.csv,confusion_efficientgcn_d.csv}
  results/stage_10_fit3d/{summary.csv,per_class_f1.csv,by_view.csv,confusion_all_efficientgcn_d.csv}
  results/stage_12_recognition_export/cpu_benchmark.json
All numbers are option (d) unless a column says otherwise. Fit3D macro-F1 is over its 5 mapped classes,
the dev and test macro-F1 over all 10 classes.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT / "reports/figures"

ARMS = ["efficientgcn", "original", "ctrgcn", "stgcn", "vjepa2"]
NAME = {"efficientgcn": "EfficientGCN-B0 final A2 (shipped)", "original": "EfficientGCN original setup",
        "ctrgcn": "CTR-GCN", "stgcn": "ST-GCN", "vjepa2": "V-JEPA 2 + probe (video)"}
SHORT = {"efficientgcn": "EffGCN A2", "original": "EffGCN orig.", "ctrgcn": "CTR-GCN", "stgcn": "ST-GCN",
         "vjepa2": "V-JEPA 2"}
CLASSES = ["barbell_biceps_curl", "chest_fly_machine", "deadlift", "lateral_raise", "leg_raises", "pull_up",
           "push_up", "squat", "tricep_dips", "tricep_pushdown"]

# reference palette slots 1-3 (validated all-pairs, light surface); text in ink colours, never series colours
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SEQ = LinearSegmentedColormap.from_list("blue_seq", ["#f2f6fc", "#2a78d6", "#0b2f5c"])

plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "figure.facecolor": SURFACE,
                     "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "axes.spines.top": False,
                     "axes.spines.right": False})


def ci(s) -> tuple[float, float]:
    lo, hi = ast.literal_eval(s) if isinstance(s, str) else (np.nan, np.nan)
    return float(lo), float(hi)


def write_table(df: pd.DataFrame, stem: str, note: str) -> None:
    df.to_csv(OUT / f"{stem}.csv", index=False)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r.values) + " |")
    (OUT / f"{stem}.md").write_text(f"{note}\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------------------------------ data
def load() -> pd.DataFrame:
    s7 = pd.read_csv(R / "stage_7_model_comparison/summary.csv")
    s8 = pd.read_csv(R / "stage_8_video/summary.csv")
    dev = pd.concat([s7, s8[s8.arm == "vjepa2"]])
    dev = dev[dev.option == "d"].set_index("arm")
    test = pd.read_csv(R / "stage_9_test/summary.csv")
    test = test[test.option == "d"].set_index("arm")
    fit = pd.read_csv(R / "stage_10_fit3d/summary.csv")
    fit = fit[(fit.set == "all") & (fit.option == "d")].set_index("arm")
    bench = {r["arm"]: r for r in json.loads((R / "stage_7_model_comparison/bench.json").read_text())["rows"]}
    bv = json.loads((R / "stage_8_video/bench_vjepa2.json").read_text())["row"]
    cpu = json.loads((R / "stage_12_recognition_export/cpu_benchmark.json").read_text())["cpu"]
    rows = []
    for a in ARMS:
        d_lo, d_hi = ci(dev.loc[a, "ci95_ens"])
        t_lo, t_hi = ci(test.loc[a, "ci95_ens"])
        f_lo, f_hi = ci(fit.loc[a, "macro_f1_ci_subject"])
        fa_lo, fa_hi = ci(fit.loc[a, "acc_ci_subject"])
        params = bv["params_total"] if a == "vjepa2" else bench[a]["params"]
        rows.append({
            "arm": a, "model": NAME[a], "params": int(params),
            "trainable_params": int(bv["params_probe_trainable"]) if a == "vjepa2" else None,
            "dev_f1": dev.loc[a, "macro_f1_ens"], "dev_lo": d_lo, "dev_hi": d_hi, "dev_acc": dev.loc[a, "top1"],
            "test_f1": test.loc[a, "macro_f1_ens"], "test_lo": t_lo, "test_hi": t_hi, "test_acc": test.loc[a, "top1"],
            "fit_f1": fit.loc[a, "macro_f1"], "fit_lo": f_lo, "fit_hi": f_hi, "fit_acc": fit.loc[a, "acc"],
            "fit_acc_lo": fa_lo, "fit_acc_hi": fa_hi,
            "gpu_ms_clip_d": bv["ms_per_clip_d"] if a == "vjepa2" else bench[a]["ms_per_clip_d"],
            "cpu_ms_update": (cpu["part2_preprocessing"]["preprocessing"]["median_ms"]
                              + cpu["part3_model"]["threads_8_default"]["live_d"]["median_ms"])
            if a == "efficientgcn" else None,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------- figures
def fig_comparison(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    sets =[("dev_f1", "dev_lo", "dev_hi", "Dev, 5-fold CV (328 clips, 10 classes)"),
            ("test_f1", "test_lo", "test_hi", "Test, Stage 9 (68 clips, 10 classes)"),
            ("fit_f1", "fit_lo", "fit_hi", "Fit3D, out of domain (210 clips, 5 classes)")]
    x = np.arange(len(df))
    for k, (m, lo, hi, lab) in enumerate(sets):
        xs = x + (k - 1) * 0.24
        ax.errorbar(xs, df[m], yerr=[df[m] - df[lo], df[hi] - df[m]], fmt="o", ms=8, color=SERIES[k],
                    ecolor=SERIES[k], elinewidth=2, capsize=0, label=lab, mec=SURFACE, mew=2, zorder=3)
        for xi, v in zip(xs, df[m]):
            ax.annotate(f3(v), (xi, v), xytext=(6, 0), textcoords="offset points", ha="left", va="center",
                        fontsize=7, color=INK2,
                        bbox=dict(boxstyle="square,pad=0.1", fc=SURFACE, ec="none"), zorder=4)
    ax.set_xticks(x, [SHORT[a] for a in df.arm])
    ax.set_ylabel("Macro-F1, option (d)")
    ax.set_ylim(0.68, 1.03)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    ax.set_title("Exercise recognition: 5 models on dev, test and Fit3D (95% CI)", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig_comparison.png", dpi=200)
    plt.close(fig)


def fig_confusion(path: Path, stem: str, title: str, rows: list, cols: list) -> None:
    m = pd.read_csv(path, index_col=0).loc[rows, cols]
    short = {c: c.replace("barbell_biceps_curl", "curl").replace("chest_fly_machine", "chest fly")
             .replace("lateral_raise", "lat. raise").replace("tricep_pushdown", "pushdown")
             .replace("tricep_dips", "dips").replace("no_prediction", "no pred.").replace("_", " ") for c in cols}
    fig, ax = plt.subplots(figsize=(0.62 * len(cols) + 2.2, 0.5 * len(rows) + 1.6))
    ax.imshow(m.values, cmap=SEQ, vmin=0, vmax=max(m.values.max(), 1), aspect="auto")
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = int(m.values[i, j])
            if v:
                dark = v > 0.55 * m.values.max()
                ax.text(j, i, str(v), ha="center", va="center", fontsize=8.5, color=SURFACE if dark else INK)
    ax.set_xticks(range(len(cols)), [short[c] for c in cols], rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(rows)), [short.get(r, r) for r in rows], fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.spines[:].set_visible(False)
    ax.set_title(title, loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"{stem}.png", dpi=200)
    plt.close(fig)


def fig_views() -> pd.DataFrame:
    t = pd.read_csv(R / "stage_9_test/camera_view_d.csv")
    f = pd.read_csv(R / "stage_10_fit3d/by_view.csv")
    f = f[f.option == "d"]
    tv = [("front_or_back", "front / back"), ("oblique", "oblique"), ("side", "side")]
    fv = [("front-oblique", "front-oblique"), ("back-oblique", "back-oblique"), ("back-single", "back, 1 camera")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    rows = []
    for ax, data, views, title in ((axes[0], t, tv, "Stage 9 test (68 clips)"),
                                   (axes[1], f, fv, "Fit3D (210 clips)")):
        x = np.arange(len(ARMS))
        for k, (v, lab) in enumerate(views):
            vals = [float(data[(data.arm == a) & (data.camera_view == v if "camera_view" in data else data.view == v)]
                          ["acc"].iloc[0]) for a in ARMS]
            n = int(data[(data.camera_view == v if "camera_view" in data else data.view == v)]["clips"].iloc[0])
            xs = x + (k - 1) * 0.24
            ax.plot(xs, vals, "o", ms=8, color=SERIES[k], mec=SURFACE, mew=2, label=f"{lab} ({n})", zorder=3)
            for xi, val in zip(xs, vals):          # middle series below its dot, so equal values never touch
                ax.annotate(f"{val:.2f}", (xi, val), xytext=(0, -13 if k == 1 else 8), textcoords="offset points",
                            ha="center", fontsize=7, color=INK2)
            for a, val in zip(ARMS, vals):
                rows.append({"set": title.split(" (")[0], "view": lab, "clips": n, "model": NAME[a],
                             "accuracy": round(val, 3)})
        ax.set_xticks(x, [SHORT[a] for a in ARMS], fontsize=8)
        ax.set_title(title, loc="left", fontsize=10)
        ax.yaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.legend(loc="lower left", frameon=False, fontsize=7.5, title="camera view (clips)", title_fontsize=7.5)
    axes[0].set_ylabel("Accuracy, option (d)")
    axes[0].set_ylim(0.5, 1.06)
    fig.suptitle("Accuracy by camera view", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig_accuracy_by_view.png", dpi=200)
    plt.close(fig)
    return pd.DataFrame(rows)


def fig_params(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for k, (m, lab) in enumerate((("dev_f1", "Dev macro-F1 (d)"), ("test_f1", "Test macro-F1 (d)"))):
        ax.plot(df.params, df[m], "o", ms=8, color=SERIES[k], mec=SURFACE, mew=2, label=lab, zorder=3)
    for _, r in df.iterrows():
        ax.annotate(SHORT[r.arm], (r.params, r.dev_f1), xytext=(7, 4), textcoords="offset points", fontsize=8,
                    color=INK2)
        ax.plot([r.params, r.params], [r.dev_f1, r.test_f1], color=GRID, lw=1.5, zorder=1)
    ax.set_xscale("log")
    ax.set_xlabel("Parameters (log scale; V-JEPA 2 = frozen encoder + probe)")
    ax.set_ylabel("Macro-F1")
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    ax.set_title("Model size vs score", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "fig_params_vs_score.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- tables
def f3(v) -> str:
    """3 decimals, half-up from the saved decimal text (0.8905 -> 0.891, as in the stage READMEs)."""
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(repr(float(v))).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def tables(df: pd.DataFrame, views: pd.DataFrame) -> None:
    head = pd.DataFrame({
        "Model": df.model,
        "Params": [f"{p / 1e6:.2f} M" for p in df.params],
        "Dev macro-F1 [95% CI]": [f"{f3(r.dev_f1)} [{f3(r.dev_lo)}, {f3(r.dev_hi)}]" for r in df.itertuples()],
        "Dev acc": df.dev_acc.map(f3),
        "Test macro-F1 [95% CI]": [f"{f3(r.test_f1)} [{f3(r.test_lo)}, {f3(r.test_hi)}]" for r in df.itertuples()],
        "Test acc": df.test_acc.map(f3),
        "Fit3D acc": df.fit_acc.map(f3),
        "Fit3D macro-F1 (5 cl.) [subject CI]": [f"{f3(r.fit_f1)} [{f3(r.fit_lo)}, {f3(r.fit_hi)}]"
                                                for r in df.itertuples()],
        "GPU ms per clip (d)": df.gpu_ms_clip_d.map(lambda v: f"{v:.0f}"),
    })
    write_table(head, "table_comparison",
                "Option (d) for every model. Sources: results/stage_7_model_comparison/summary.csv and bench.json "
                "(dev, params, GPU ms), results/stage_8_video/summary.csv and bench_vjepa2.json (V-JEPA 2 dev, "
                "params, ms), results/stage_9_test/summary.csv (test), results/stage_10_fit3d/summary.csv "
                "(set 'all', subject-clustered CI). GPU ms per clip = median clip of 150 frames on the RTX 3080 "
                "Laptop GPU. Generated by scripts/make_paper_figures.py.")
    pc = {"dev": pd.concat([pd.read_csv(R / "stage_7_model_comparison/per_class_f1.csv", index_col=0),
                            pd.read_csv(R / "stage_8_video/per_class_f1.csv", index_col=0)[["vjepa2_d"]]], axis=1),
          "test": pd.read_csv(R / "stage_9_test/per_class_f1.csv", index_col=0)}
    fit = pd.read_csv(R / "stage_10_fit3d/per_class_f1.csv")
    fit = fit[(fit.set == "all") & (fit.option == "d")].set_index("arm")
    rows = []
    for c in CLASSES:
        r = {"Class": c}
        for a in ARMS:
            r[f"{SHORT[a]} dev"] = pc["dev"].loc[c, f"{a}_d"]
            r[f"{SHORT[a]} test"] = pc["test"].loc[c, f"{a}_d"]
            r[f"{SHORT[a]} Fit3D"] = fit.loc[a, c] if c in fit.columns else None
        rows.append(r)
    write_table(pd.DataFrame(rows), "table_per_class_f1",
                "Per-class F1, option (d). Sources: results/stage_7_model_comparison/per_class_f1.csv, "
                "results/stage_8_video/per_class_f1.csv (dev), results/stage_9_test/per_class_f1.csv (test), "
                "results/stage_10_fit3d/per_class_f1.csv (set 'all'; Fit3D has only 5 of the 10 classes, empty "
                "cells = class not in Fit3D). Test per-class F1 rests on 4-12 clips per class.")
    write_table(views, "table_accuracy_by_view",
                "Accuracy by camera view, option (d). Sources: results/stage_9_test/camera_view_d.csv, "
                "results/stage_10_fit3d/by_view.csv. Fit3D has no true side view.")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = load()
    fig_comparison(df)
    fig_confusion(R / "stage_9_test/confusion_efficientgcn_d.csv", "fig_confusion_final_a2_test",
                  "EfficientGCN final A2, option (d): Stage 9 test (68 clips)", CLASSES, CLASSES)
    fig_confusion(R / "stage_10_fit3d/confusion_all_efficientgcn_d.csv", "fig_confusion_final_a2_fit3d",
                  "EfficientGCN final A2, option (d): Fit3D (210 clips)",
                  ["barbell_biceps_curl", "deadlift", "lateral_raise", "push_up", "squat"],
                  CLASSES + ["no_prediction"])
    views = fig_views()
    fig_params(df)
    tables(df, views)
    df.to_csv(OUT / "numbers_used.csv", index=False)
    print("wrote", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
