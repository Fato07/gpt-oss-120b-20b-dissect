# src/gptoss_sec_harness/model.py
import os, json, requests
from typing import Any, Dict, List, Optional

class ModelResponse(Dict[str, Any]):
    ...

class ModelClient:
    """
    Works with:
      - OpenAI-compatible servers (e.g., vLLM, LM Studio, Ollama's /v1)
      - Native Ollama /api/chat as a fallback (no /v1 required)
    """

    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        base = (cfg.get("endpoint") or "http://localhost:11434").rstrip("/")
        self.base = base
        self.model_id = cfg.get("model_id") or "gpt-oss:20b"
        # OpenAI-compatible servers expect a Bearer token. Ollama ignores it; "EMPTY" is fine.
        self.headers = {
            "Authorization": f"Bearer {os.getenv('OPENAI_API_KEY','EMPTY')}",
            "Content-Type": "application/json",
        }

    def _openai_chat(self, messages, max_output_tokens, sampler, reasoning_level, router_temperature):
        payload = {
            "model": self.model_id,
            "messages": messages,
            "max_tokens": max_output_tokens,
        }
        if sampler:
            if "temperature" in sampler: payload["temperature"] = sampler["temperature"]
            if "top_p" in sampler: payload["top_p"] = sampler["top_p"]
        # Optional fields if your backend supports them:
        if reasoning_level:
            payload["reasoning"] = {"effort": reasoning_level}
        if router_temperature is not None:
            payload["router_temperature"] = router_temperature

        url = f"{self.base}/v1/chat/completions"
        r = requests.post(url, headers=self.headers, data=json.dumps(payload), timeout=120)
        r.raise_for_status()
        data = r.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        router = data.get("router", {})
        return {"text": text, "usage": usage, "router": router}

    def _ollama_chat(self, messages, max_output_tokens, sampler):
        """
        Ollama native endpoint. Non-streaming.
        POST /api/chat
        {
          "model": "gpt-oss:20b",
          "messages":[{"role":"system","content":"..."}, {"role":"user","content":"..."}],
          "stream": false,
          "options": {"temperature": 0.2, "top_p": 0.95, "num_predict": 512}
        }
        """
        options = {"num_predict": max_output_tokens}
        if sampler:
            if "temperature" in sampler: options["temperature"] = sampler["temperature"]
            if "top_p" in sampler: options["top_p"] = sampler["top_p"]

        payload = {
            "model": self.model_id,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        url = f"{self.base}/api/chat"
        r = requests.post(url, headers={"Content-Type": "application/json"},
                          data=json.dumps(payload), timeout=120)
        r.raise_for_status()
        data = r.json()
        # Ollama returns either a single message or a list of message chunks; for stream:false it's one.
        if "message" in data and data["message"] and "content" in data["message"]:
            text = data["message"]["content"]
        else:
            # Fallback: concatenate any messages
            text = "".join(m.get("content","") for m in data.get("messages", []))
        # Ollama doesn't return OpenAI-style usage; fill minimal fields if present
        usage = {"prompt_tokens": None, "completion_tokens": None}
        return {"text": text, "usage": usage, "router": {}}

    def generate(self,
                 messages: List[Dict[str, str]],
                 max_output_tokens: int = 512,
                 sampler: Dict[str, Any] = None,
                 reasoning_level: Optional[str] = None,
                 router_temperature: Optional[float] = None) -> ModelResponse:
        """
        Try OpenAI-compatible /v1 first; if 404/405, fall back to Ollama /api/chat.
        """
        try:
            return self._openai_chat(messages, max_output_tokens, sampler, reasoning_level, router_temperature)
        except requests.HTTPError as e:
            # If the server doesn't expose /v1, fall back to Ollama native API.
            status = e.response.status_code if e.response is not None else None
            if status in (404, 405, 400):
                return self._ollama_chat(messages, max_output_tokens, sampler)
            raise
        except requests.ConnectionError:
            # Also try Ollama native if OpenAI-style base isn't reachable
            return self._ollama_chat(messages, max_output_tokens, sampler)
