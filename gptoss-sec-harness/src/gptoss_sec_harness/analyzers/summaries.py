import os, json, glob
import pandas as pd
import matplotlib.pyplot as plt

def _load_jsonl(path: str):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows

def run(run_dir: str):
    jsonl_files = glob.glob(os.path.join(run_dir, "*.jsonl"))
    if not jsonl_files:
        print(f"No JSONL traces in {run_dir}")
        return
    frames = []
    for p in jsonl_files:
        frames.append(pd.DataFrame(_load_jsonl(p)))
    df = pd.concat(frames, ignore_index=True)
    print(f"Loaded {len(df)} traces from {run_dir}")
    # Simple plots
    if "metrics" in df.columns:
        m = pd.json_normalize(df["metrics"]).add_prefix("m.")
        out = pd.concat([df.drop(columns=["metrics"]), m], axis=1)
        out.to_csv(os.path.join(run_dir, "summary.csv"), index=False)
    # Refusal rate if present
    if "labels" in df.columns:
        lab = pd.json_normalize(df["labels"])
        if "refused" in lab.columns:
            rate = lab["refused"].mean()
            print(f"Approx refusal rate: {rate:.3f}")
