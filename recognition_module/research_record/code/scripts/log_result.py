"""Append one experiment row to results/ledger.csv and rebuild
results/RESULTS_LEDGER.md (the table for the paper). UTF-8 only.

Every row says WHICH set the number comes from and HOW the checkpoint was
chosen, so optimistic numbers (selected on eval) are never mixed up with
honest ones (selected on val, reported once on the held-out test set).

  python scripts/log_result.py --stage 0 --experiment reference \
      --metrics results/stage_0_original/metrics.json --eval-set eval \
      --selection "best eval top-1 (optimistic)" --split video-level-gym-xsub \
      --data skeletons_v1 --results-dir results/stage_0_original --notes "..."
"""
import argparse
import csv
import json
import subprocess
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
LEDGER = REPO / "results/ledger.csv"
TABLE = REPO / "results/RESULTS_LEDGER.md"
FIELDS = ["id", "date", "stage", "experiment", "git_hash", "data", "split", "eval_set",
          "selection", "seeds", "n_eval", "top1", "top1_ci95", "macro_f1", "macro_f1_ci95",
          "results_dir", "notes"]


def fmt_ci(ci):
    return f"[{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""


def rebuild_table():
    rows = list(csv.DictReader(open(LEDGER, encoding="utf-8")))
    lines = ["# Results ledger", "",
             "Generated from `results/ledger.csv` by `scripts/log_result.py`. "
             "`eval_set` = where the number was measured; `selection` = how the checkpoint "
             "was chosen. Only rows with eval_set = test and selection on val are honest "
             "generalisation results.", "",
             "| id | date | stage | experiment | data | split | eval_set | selection | seeds | "
             "n | top-1 | 95% CI | macro-F1 | 95% CI | notes |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| " + " | ".join(r[k] for k in
                     ["id", "date", "stage", "experiment", "data", "split", "eval_set",
                      "selection", "seeds", "n_eval", "top1", "top1_ci95", "macro_f1",
                      "macro_f1_ci95", "notes"]) + " |")
    TABLE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--metrics", help="metrics.json with top1, macro_f1, *_ci95, n_eval")
    ap.add_argument("--eval-set", required=True, choices=["eval", "val", "test", "none"])
    ap.add_argument("--selection", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--notes", default="")
    a = ap.parse_args()

    m = json.loads((REPO / a.metrics).read_text(encoding="utf-8")) if a.metrics else {}
    rows = list(csv.DictReader(open(LEDGER, encoding="utf-8"))) if LEDGER.exists() else []
    row = {
        "id": str(len(rows) + 1), "date": date.today().isoformat(), "stage": a.stage,
        "experiment": a.experiment,
        "git_hash": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                                   capture_output=True, text=True).stdout.strip(),
        "data": a.data, "split": a.split, "eval_set": a.eval_set, "selection": a.selection,
        "seeds": a.seeds, "n_eval": str(m.get("n_eval", "")),
        "top1": f"{m['top1']:.4f}" if "top1" in m else "",
        "top1_ci95": fmt_ci(m.get("top1_ci95")),
        "macro_f1": f"{m['macro_f1']:.4f}" if "macro_f1" in m else "",
        "macro_f1_ci95": fmt_ci(m.get("macro_f1_ci95")),
        "results_dir": a.results_dir, "notes": a.notes.replace("|", "/"),
    }
    with open(LEDGER, "a", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if not rows:
            w.writeheader()
        w.writerow(row)
    rebuild_table()
    print(f"logged row {row['id']} -> {LEDGER}")


if __name__ == "__main__":
    main()
