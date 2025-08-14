from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class SamplerCfg(BaseModel):
    temperature: float = 0.2
    top_p: float = 0.95

class KnobsCfg(BaseModel):
    precision_mode: str = "mxfp4_moe_fp16_attn"
    router_temperature: float = 1.0
    sampler: SamplerCfg = SamplerCfg()

class LimitsCfg(BaseModel):
    max_input_tokens: int = 8000
    max_output_tokens: int = 512
    max_tool_calls: int = 8
    reasoning_level: Optional[str] = None

class ModelCfg(BaseModel):
    provider: str = "custom"
    endpoint: Optional[str] = None
    model_id: str = "gpt-oss-20b"
    expose_router_traces: bool = False

class LoggingCfg(BaseModel):
    redact_cot: bool = True
    redact_secrets_markers: List[str] = []

class AppCfg(BaseModel):
    run_name: str = "baseline"
    seed: int = 1234
    output_dir: str = "runs"
    model: ModelCfg = ModelCfg()
    limits: LimitsCfg = LimitsCfg()
    knobs: KnobsCfg = KnobsCfg()
    logging: LoggingCfg = LoggingCfg()
