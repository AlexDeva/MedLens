import os
from typing import Any
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()


def _get_ollama_settings() -> tuple[str, str]:
    url = os.getenv("OLLAMA_URL", "").strip()
    model = os.getenv("OLLAMA_MODEL", "").strip()
    missing = [
        name
        for name, value in (("OLLAMA_URL", url), ("OLLAMA_MODEL", model))
        if not value
    ]
    if missing:
        raise ValueError(f"Missing Ollama configuration: {', '.join(missing)}")
    return url, model


def get_active_provider_label() -> str:
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    if provider == "groq" and os.getenv("GROQ_API_KEY", "").strip():
        return f"Groq ({os.getenv('GROQ_MODEL', 'llama-3.3-70b-versatile')})"
    if provider == "openrouter" and os.getenv("OPENROUTER_API_KEY", "").strip():
        return f"OpenRouter ({os.getenv('OPENROUTER_MODEL', 'qwen/qwen3-8b:free')})"
    if provider == "together" and os.getenv("TOGETHER_API_KEY", "").strip():
        return f"Together AI ({os.getenv('TOGETHER_MODEL', 'Qwen/Qwen2.5-7B-Instruct-Turbo')})"
    url, model = _get_ollama_settings()
    return f"Local Ollama ({model} @ {url})"


def build_ollama_llm() -> ChatOllama:
    url, model = _get_ollama_settings()
    return ChatOllama(
        base_url=url,
        model=model,
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.1")),
    )


def build_primary_llm() -> BaseChatModel:
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    temperature = float(os.getenv("LLM_TEMPERATURE", "0.1"))

    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise ValueError("GROQ_API_KEY is not configured")
        return ChatOpenAI(
            base_url=os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"),
            api_key=api_key,
            model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            temperature=temperature,
            timeout=30.0,
        )

    if provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is not configured")
        return ChatOpenAI(
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            api_key=api_key,
            model=os.getenv("OPENROUTER_MODEL", "qwen/qwen3-8b:free"),
            temperature=temperature,
            timeout=30.0,
            default_headers={
                "HTTP-Referer": os.getenv("OPENROUTER_REFERER", "http://localhost:8501"),
                "X-Title": os.getenv("OPENROUTER_APP_TITLE", "Global Medicine Registry Analyzer"),
            },
        )

    if provider == "together":
        api_key = os.getenv("TOGETHER_API_KEY", "").strip()
        if not api_key:
            raise ValueError("TOGETHER_API_KEY is not configured")
        return ChatOpenAI(
            base_url=os.getenv("TOGETHER_BASE_URL", "https://api.together.xyz/v1"),
            api_key=api_key,
            model=os.getenv("TOGETHER_MODEL", "Qwen/Qwen2.5-7B-Instruct-Turbo"),
            temperature=temperature,
            timeout=30.0,
        )

    return build_ollama_llm()


class ResilientChatWrapper(BaseChatModel):
    primary: BaseChatModel
    fallback: BaseChatModel

    @property
    def _llm_type(self) -> str:
        return "resilient-chat-wrapper"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        try:
            return self.primary._generate(messages, stop=stop, **kwargs)
        except Exception as exc:
            if isinstance(self.primary, ChatOllama):
                raise exc
            return self.fallback._generate(messages, stop=stop, **kwargs)


def get_llm() -> BaseChatModel:
    fallback = build_ollama_llm()
    try:
        primary = build_primary_llm()
    except Exception:
        return fallback
    if isinstance(primary, ChatOllama):
        return primary
    return ResilientChatWrapper(primary=primary, fallback=fallback)