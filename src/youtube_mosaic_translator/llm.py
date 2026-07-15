from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Literal

from openai import OpenAI

ProviderName = Literal["deepseek", "openai"]
TaskName = Literal[
    "script",
    "planner",
    "replacement_plan",
    "transcription",
    "translation",
    "tts",
]


@dataclass(frozen=True)
class LLMConfig:
    provider: ProviderName
    api_key: str
    model: str
    base_url: str | None = None


DEFAULT_TASK_PROVIDER: dict[TaskName, ProviderName] = {
    "script": "deepseek",
    "planner": "deepseek",
    "replacement_plan": "deepseek",
    "transcription": "openai",
    "translation": "openai",
    "tts": "openai",
}


def client_for_task(task: TaskName) -> tuple[OpenAI, str]:
    config = config_for_provider(DEFAULT_TASK_PROVIDER[task])
    return client_for_provider(config.provider), config.model


def client_for_provider(provider: ProviderName) -> OpenAI:
    config = config_for_provider(provider)
    kwargs: dict[str, Any] = {"api_key": config.api_key}
    if config.base_url:
        kwargs["base_url"] = config.base_url
    return OpenAI(**kwargs)


def config_for_provider(provider: ProviderName) -> LLMConfig:
    if provider == "deepseek":
        api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY is not set")
        return LLMConfig(
            provider="deepseek",
            api_key=api_key,
            base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1").strip(),
            model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat").strip(),
        )

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    base_url = os.getenv("OPENAI_BASE_URL", "").strip() or None
    return LLMConfig(
        provider="openai",
        api_key=api_key,
        base_url=base_url,
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
    )


def chat_text(
    task: TaskName,
    *,
    system: str,
    user: str,
    temperature: float = 0.2,
) -> str:
    client, model = client_for_task(task)
    return _chat_completion(client, model, system=system, user=user, temperature=temperature)


def chat_json(
    task: TaskName,
    *,
    system: str,
    user: str,
    temperature: float = 0.1,
    fallback_to_openai: bool = True,
) -> Any:
    raw = chat_text(task, system=system, user=user, temperature=temperature)
    try:
        return parse_json_response(raw)
    except RuntimeError:
        if not fallback_to_openai or DEFAULT_TASK_PROVIDER[task] == "openai":
            raise
        raw = _chat_text_with_provider(
            "openai",
            system=system,
            user=user,
            temperature=temperature,
        )
        return parse_json_response(raw)


def _chat_completion(
    client: OpenAI,
    model: str,
    *,
    system: str,
    user: str,
    temperature: float,
) -> str:
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    }
    if _supports_custom_temperature(model):
        kwargs["temperature"] = temperature
    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content or ""


def _supports_custom_temperature(model: str) -> bool:
    lowered = model.lower()
    return not (
        lowered.startswith("gpt-5")
        or lowered.startswith("o1")
        or lowered.startswith("o3")
        or lowered.startswith("o4")
    )


def parse_json_response(raw_text: str) -> Any:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"(\{.*\}|\[.*\])", cleaned, flags=re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
    raise RuntimeError(f"LLM response was not valid JSON: {raw_text}")


def _chat_text_with_provider(
    provider: ProviderName,
    *,
    system: str,
    user: str,
    temperature: float,
) -> str:
    config = config_for_provider(provider)
    kwargs: dict[str, Any] = {"api_key": config.api_key}
    if config.base_url:
        kwargs["base_url"] = config.base_url
    client = OpenAI(**kwargs)
    return _chat_completion(client, config.model, system=system, user=user, temperature=temperature)
