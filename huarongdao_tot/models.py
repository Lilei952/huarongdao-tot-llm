"""
LLM 抽象层
"""
import os
import time
import json
import requests

completion_tokens = 0
prompt_tokens = 0
api_calls = 0

# Anthropic 兼容端点
BASE_URL = "https://api.deepseek.com/anthropic"
API_KEY = "sk..."
DEFAULT_MODEL = "deepseek-chat"

def _api_request(
    messages: list[dict],
    model: str = DEFAULT_MODEL,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    stop: list[str] | None = None,
    system: str = "",
) -> str | None:
    global completion_tokens, prompt_tokens, api_calls

    url = f"{BASE_URL}/v1/messages"
    headers = {
        "x-api-key": API_KEY,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }

    body = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "messages": messages,
    }
    if system:
        body["system"] = system
    if stop:
        body["stop_sequences"] = stop

    try:
        resp = requests.post(url, headers=headers, json=body, timeout=120)
        api_calls += 1
        if resp.status_code == 200:
            data = resp.json()
            usage = data.get("usage", {})
            prompt_tokens += usage.get("input_tokens", 0)
            completion_tokens += usage.get("output_tokens", 0)
            content = data.get("content", [])
            if content and len(content) > 0:
                return content[0].get("text", "")
        else:
            print(f"  [API {resp.status_code}] {resp.text[:200]}")
        return None
    except requests.RequestException as e:
        print(f"  [API 网络错误] {e}")
        return None

def gpt(
    prompt: str,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.7,
    max_tokens: int = 1024,
    n: int = 1,
    stop: list[str] | None = None,
    system: str = "",
) -> list[str]:
    outputs: list[str] = []
    for _ in range(n):
        text = _api_request(
            messages=[{"role": "user", "content": prompt}],
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            stop=stop,
            system=system,
        )
        if text is None:
            time.sleep(1)
            text = _api_request(
                messages=[{"role": "user", "content": prompt}],
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                stop=stop,
                system=system,
            )
        outputs.append(text or "")
    return outputs

def usage_info(model: str = DEFAULT_MODEL) -> dict:
    cost = (prompt_tokens / 1_000_000) * 0.27 + (completion_tokens / 1_000_000) * 1.10
    return {
        "model": model,
        "api_calls": api_calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "estimated_cost_usd": round(cost, 6),
    }
