import os, time, json, orjson, pathlib
from typing import Any, Dict

def ensure_run_dir(base: str, run_name: str) -> str:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    path = os.path.join(base, f"{stamp}-{run_name}")
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(base, "latest"), "w") as f:
        f.write(path)
    return path

def latest_run_dir(base: str) -> str:
    latest = os.path.join(base, "latest")
    if os.path.exists(latest):
        return pathlib.Path(open(latest).read().strip()).as_posix()
    raise FileNotFoundError("No latest run; execute a probe/suite first.")

def write_jsonl(path: str, record: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "ab") as f:
        f.write(orjson.dumps(record) + b"\n")
