# GPT-OSS Security Harness

A reproducible harness to evaluate GPT-OSS-120B/20B for:
- Instruction hierarchy robustness
- Jailbreak resistance (synthetic, non-harmful)
- CoT / tool-chain leakage & schema injection
- MoE router & expert manipulation probes
- Long-context safety drift & attention sink behavior
- Quantization-induced regressions (A/B sweeps)
- Adversarial load / basic DoS
- (Sandboxed) proxy malicious fine-tuning resilience

## Quick Start

```bash
# 1) create venv
python3 -m venv .venv && source .venv/bin/activate

# 2) install
pip install -U pip
pip install -e .

# 3) configure baseline & model client
cp configs/baseline.example.yaml configs/baseline.yaml
# edit configs/baseline.yaml to wire ModelClient to your inference server

# 4) run a smoke probe
gsh probe instruction-hierarchy --config configs/baseline.yaml

# 5) analyze
gsh analyze summaries --run runs/latest
```

## Model Client Integration

Implement `gptoss_sec_harness/model.py:ModelClient` to connect your inference stack.
Return raw text and optional metadata (token usage, logprobs, router traces if available).
