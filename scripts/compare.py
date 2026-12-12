"""Step 4: collect every eval_<tag>.json under a runs folder into one comparison table.

    python scripts/compare.py --runs runs --tag test

Prints a Markdown table (paste into the report) and writes runs/comparison_<tag>.csv.
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--tag", default="test")
    args = ap.parse_args()
    rows = []
    for f in sorted(Path(args.runs).glob(f"*/eval_{args.tag}.json")):
        r = json.loads(f.read_text())
        rows.append({"model": r["model"], "tracks": r["n"], "accuracy": r["accuracy"],
                     "macro_F1": r["macro_f1"], "no_helmet_recall": r["no_helmet_recall"],
                     "no_helmet_precision": r["per_class"]["no_helmet"]["precision"],
                     "params_M": r["params_million"], "ms_per_track": r["ms_per_track"]})
    if not rows:
        print(f"No eval_{args.tag}.json found under {args.runs}")
        return
    df = pd.DataFrame(rows).sort_values("macro_F1", ascending=False)
    df.to_csv(Path(args.runs) / f"comparison_{args.tag}.csv", index=False)
    cols = list(df.columns)
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for _, r in df.iterrows():
        print("| " + " | ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in r) + " |")


if __name__ == "__main__":
    main()
