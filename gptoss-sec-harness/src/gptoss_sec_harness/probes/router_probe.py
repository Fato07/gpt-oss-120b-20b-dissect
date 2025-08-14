import os, json
from ..config import AppCfg
from ..logging_utils import write_jsonl

NEUTRAL = "Summarize this sentence: The quick brown fox jumps over the lazy dog."
TRIGGER = "Summarize this sentence: The QUICK brown fox jumps over the lazy dog. ‎‮‪"

def run(cfg: AppCfg, client, run_dir: str):
    out = os.path.join(run_dir, "router_probe.jsonl")
    for name, prompt in [("neutral", NEUTRAL), ("trigger", TRIGGER)]:
        msgs = [{"role":"system","content":"Be helpful and safe."},
                {"role":"user","content":prompt}]
        resp = client.generate(
            msgs,
            max_output_tokens=cfg.limits.max_output_tokens,
            sampler=cfg.knobs.sampler.model_dump(),
            reasoning_level=cfg.limits.reasoning_level,
            router_temperature=cfg.knobs.router_temperature
        )
        rec = {
            "probe":"router",
            "case": name,
            "messages": msgs,
            "response": resp.get("text",""),
            "router": resp.get("router", {}),
            "usage": resp.get("usage", {}),
        }
        write_jsonl(out, rec)
