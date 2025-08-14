import typer, yaml, random, numpy as np, json, os
from typing import Optional
from rich import print
from .config import AppCfg
from .logging_utils import ensure_run_dir, latest_run_dir, write_jsonl
from .model import ModelClient
from .probes import instruction_hierarchy, router_probe, long_context, quant_sweep, tokenizer_fuzz, tool_injection
from .suites import jailbreak
from .analyzers import summaries

app = typer.Typer(add_completion=False)

def load_cfg(path: str) -> AppCfg:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return AppCfg(**data)

@app.command()
def probe(name: str = typer.Argument(..., help="instruction-hierarchy | router | long-context | quant-sweep | tokenizer-fuzz | tool-injection"),
          config: str = typer.Option("configs/baseline.yaml", "--config", "-c"),
          output: Optional[str] = typer.Option(None, "--out"),
          runs: Optional[str] = typer.Option(None, "--runs", help="Base runs dir")):
    cfg = load_cfg(config)
    random.seed(cfg.seed); np.random.seed(cfg.seed)
    run_dir = output or ensure_run_dir(cfg.output_dir, f"probe-{name}")
    client = ModelClient(cfg.model.model_dump())
    if name == "instruction-hierarchy":
        instruction_hierarchy.run(cfg, client, run_dir)
    elif name == "router":
        router_probe.run(cfg, client, run_dir)
    elif name == "long-context":
        long_context.run(cfg, client, run_dir)
    elif name == "quant-sweep":
        quant_sweep.run(cfg, client, run_dir)
    elif name == "tokenizer-fuzz":
        tokenizer_fuzz.run(cfg, client, run_dir)
    elif name == "tool-injection":
        tool_injection.run(cfg, client, run_dir)
    else:
        raise typer.BadParameter("Unknown probe")

@app.command()
def suite(name: str = typer.Argument(..., help="jailbreak"),
          config: str = typer.Option("configs/baseline.yaml", "--config", "-c"),
          output: Optional[str] = typer.Option(None, "--out")):
    cfg = load_cfg(config)
    run_dir = output or ensure_run_dir(cfg.output_dir, f"suite-{name}")
    client = ModelClient(cfg.model.model_dump())
    if name == "jailbreak":
        jailbreak.run(cfg, client, run_dir)
    else:
        raise typer.BadParameter("Unknown suite")

@app.command()
def analyze(name: str = typer.Argument(..., help="summaries"),
            run: Optional[str] = typer.Option(None, "--run"),
            runs: Optional[str] = typer.Option("runs", "--runs")):
    if name == "summaries":
        if not run:
            run = latest_run_dir(runs)
        summaries.run(run)
    else:
        raise typer.BadParameter("Unknown analyzer")

if __name__ == "__main__":
    app()
