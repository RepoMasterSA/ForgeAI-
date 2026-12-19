"""Provider-neutral chat client for Ollama, Groq, OpenAI, Anthropic, Gemini and OpenRouter."""
import json
import re
import time

import requests

from .config import settings


class LLMClient:
    def __init__(self, timeout=35, retries=1, provider=None, model=None, max_output_tokens=None):
        self.timeout = timeout
        self.retries = retries
        self.provider = (provider or settings.llm_provider).lower()

        defaults = {
            "ollama": settings.ollama_model,
            "groq": settings.groq_model,
            "openai": settings.openai_model,
            "anthropic": settings.anthropic_model,
            "gemini": settings.gemini_model,
            "openrouter": settings.openrouter_model,
        }
        self.model = model or defaults.get(self.provider)
        self.max_output_tokens = max_output_tokens or settings.llm_max_output_tokens
        self.last_successful_call = False
        self.last_usage = {}
        self.last_latency_seconds = 0.0
        self.last_error = None
        self._health_cache = None
        self._health_checked_at = 0

    def _api_key(self):
        return {
            "groq": settings.groq_api_key,
            "openai": settings.openai_api_key,
            "anthropic": settings.anthropic_api_key,
            "gemini": settings.gemini_api_key,
            "openrouter": settings.openrouter_api_key,
        }.get(self.provider, "")

    def health(self, refresh=False):
        now = time.time()
        if not refresh and self._health_cache and now - self._health_checked_at < 15:
            return self._health_cache

        if self.provider == "ollama":
            try:
                response = requests.get(
                    f"{settings.ollama_base_url}/api/tags", timeout=5
                )
                response.raise_for_status()
                models = [
                    item.get("name", "")
                    for item in response.json().get("models", [])
                ]
                ready = any(self.model in installed for installed in models)
                result = {
                    "provider": self.provider,
                    "model": self.model,
                    "available": ready,
                    "reason": None if ready else f"Model {self.model} is not installed",
                }
            except Exception as exc:
                result = {
                    "provider": self.provider,
                    "model": self.model,
                    "available": False,
                    "reason": str(exc),
                }
        elif self.provider in {"groq", "openai", "anthropic", "gemini", "openrouter"}:
            key = self._api_key()
            ready = bool(key and self.model)
            result = {
                "provider": self.provider,
                "model": self.model,
                "available": ready,
                "reason": None if ready else (
                    f"{self.provider.upper()} API key or model ID is missing"
                ),
                "credential_configured": bool(key),
                "connection_verified": False,
            }
        else:
            result = {
                "provider": self.provider,
                "model": self.model,
                "available": False,
                "reason": f"Unsupported provider: {self.provider}",
            }

        self._health_cache = result
        self._health_checked_at = now
        return result

    def _request(self, system, prompt, temperature):
        key = self._api_key()

        if self.provider == "ollama":
            return requests.post(
                f"{settings.ollama_base_url}/api/chat",
                json={
                    "model": self.model,
                    "stream": False,
                    "think": False,            # Qwen3: skip the (slow) reasoning phase
                    "keep_alive": "30m",       # don't reload the model between calls
                    "options": {
                        "temperature": temperature,
                        "num_predict": self.max_output_tokens,
                        "num_ctx": 4096,
                    },
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt + "\n/no_think"},
                    ],
                },
                timeout=self.timeout,
            )

        if self.provider == "groq":
            url = "https://api.groq.com/openai/v1/chat/completions"
            headers = {"Authorization": f"Bearer {key}"}
            body = {
                "model": self.model,
                "temperature": temperature,
                "max_tokens": self.max_output_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            }
        elif self.provider == "openrouter":
            url = "https://openrouter.ai/api/v1/chat/completions"
            headers = {"Authorization": f"Bearer {key}"}
            body = {
                "model": self.model,
                "temperature": temperature,
                "max_tokens": self.max_output_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            }
        elif self.provider == "openai":
            url = "https://api.openai.com/v1/responses"
            headers = {"Authorization": f"Bearer {key}"}
            body = {
                "model": self.model,
                "instructions": system,
                "input": prompt,
                "max_output_tokens": self.max_output_tokens,
            }
        elif self.provider == "anthropic":
            url = "https://api.anthropic.com/v1/messages"
            headers = {
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
            }
            body = {
                "model": self.model,
                "max_tokens": self.max_output_tokens,
                "temperature": temperature,
                "system": system,
                "messages": [{"role": "user", "content": prompt}],
            }
        elif self.provider == "gemini":
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self.model}:generateContent"
            )
            headers = {"x-goog-api-key": key}
            body = {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": temperature,
                    "maxOutputTokens": self.max_output_tokens,
                },
            }
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

        headers["Content-Type"] = "application/json"
        return requests.post(url, headers=headers, json=body, timeout=self.timeout)

    def complete(self, system, prompt, temperature=0.1):
        self.last_successful_call = False
        self.last_usage = {}
        self.last_error = None

        health = self.health()
        if not health["available"]:
            self.last_error = health.get("reason")
            return None

        for attempt in range(self.retries + 1):
            started = time.perf_counter()
            try:
                response = self._request(system, prompt, temperature)
                response.raise_for_status()
                data = response.json()

                if self.provider == "ollama":
                    content = data.get("message", {}).get("content")
                    self.last_usage = {
                        "input_tokens": data.get("prompt_eval_count"),
                        "output_tokens": data.get("eval_count"),
                    }
                elif self.provider in {"groq", "openrouter"}:
                    choices = data.get("choices", [])
                    message = choices[0].get("message", {}) if choices else {}
                    content = message.get("content")
                    usage = data.get("usage", {})
                    self.last_usage = {
                        "input_tokens": usage.get("prompt_tokens"),
                        "output_tokens": usage.get("completion_tokens"),
                    }
                elif self.provider == "openai":
                    content = data.get("output_text")
                    if not content:
                        parts = [
                            part.get("text", "")
                            for item in data.get("output", [])
                            for part in item.get("content", [])
                            if part.get("type") == "output_text"
                        ]
                        content = "".join(parts)
                    usage = data.get("usage", {})
                    self.last_usage = {
                        "input_tokens": usage.get("input_tokens"),
                        "output_tokens": usage.get("output_tokens"),
                    }
                elif self.provider == "anthropic":
                    content = "".join(
                        item.get("text", "")
                        for item in data.get("content", [])
                        if item.get("type") == "text"
                    )
                    usage = data.get("usage", {})
                    self.last_usage = {
                        "input_tokens": usage.get("input_tokens"),
                        "output_tokens": usage.get("output_tokens"),
                    }
                else:  # Gemini
                    candidates = data.get("candidates", [])
                    parts = (
                        candidates[0].get("content", {}).get("parts", [])
                        if candidates else []
                    )
                    content = "".join(
                        item.get("text", "")
                        for item in parts
                        if item.get("text")
                    )
                    usage = data.get("usageMetadata", {})
                    self.last_usage = {
                        "input_tokens": usage.get("promptTokenCount"),
                        "output_tokens": usage.get("candidatesTokenCount"),
                    }

                self.last_latency_seconds = round(time.perf_counter() - started, 3)

                if isinstance(content, list):
                    content = "".join(
                        item.get("text", "")
                        for item in content
                        if isinstance(item, dict)
                    )
                # Remove Qwen3 reasoning traces before returning the answer.
                if self.provider == "ollama" and isinstance(content, str):
                    content = re.sub(
                        r"<think>.*?</think>",
                        "",
                        content,
                        flags=re.IGNORECASE | re.DOTALL
                    ).strip()

                self.last_successful_call = bool(
                    isinstance(content, str) and content.strip()
                )
                if not self.last_successful_call:
                    self.last_error = "Provider returned an empty response"
                return content if self.last_successful_call else None

            except Exception as exc:
                self.last_latency_seconds = round(time.perf_counter() - started, 3)
                self.last_error = f"{type(exc).__name__}: {exc}"
                # Never retry permanent client errors or rate limits: each retry
                # wastes quota and cannot fix a 4xx response.
                status = getattr(exc, "response", None)
                status = getattr(status, "status_code", None)
                if status == 429 or (status is not None and 400 <= status < 500):
                    return None
                if attempt >= self.retries:
                    return None
                time.sleep(0.5 * (attempt + 1))
        return None

    def json(self, system, prompt):
        raw = self.complete(system, prompt)
        if not raw:
            return None

        text = raw.strip()
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
            if not match:
                return None
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                return None
