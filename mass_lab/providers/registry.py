"""Centralized, provider-independent AI model registry and inference wrappers."""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests


@dataclass
class ProviderStatus:
    name: str
    mode: str  # "Local" | "Cloud" | "Built-in"
    available: bool
    models: list[str]
    details: str


def _get_secret(key: str) -> str | None:
    """Read credential from environment variables first, then Streamlit secrets if available."""
    val = os.environ.get(key)
    if val:
        return val.strip()
    try:
        import streamlit as st

        if key in st.secrets:
            sec = str(st.secrets[key]).strip()
            return sec or None
    except Exception:
        pass
    return None


def check_ollama_status(base_url: str | None = None) -> ProviderStatus:
    """Check if a local Ollama server is reachable without blocking startup."""
    url = (base_url or _get_secret("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
    try:
        resp = requests.get(f"{url}/api/tags", timeout=0.8)
        if resp.status_code == 200:
            data = resp.json()
            models = [m.get("name", "") for m in data.get("models", []) if m.get("name")]
            return ProviderStatus(
                name="Ollama (Local)",
                mode="Local",
                available=True,
                models=models or ["(no models pulled)"],
                details=f"Connected to {url}",
            )
    except Exception:
        pass
    return ProviderStatus(
        name="Ollama (Local)",
        mode="Local",
        available=False,
        models=[],
        details=f"Not reachable at {url}. Start Ollama locally to enable local LLM inference.",
    )


def check_openai_compatible_status() -> ProviderStatus:
    """Check if OpenAI-compatible credentials are configured via env or st.secrets."""
    api_key = _get_secret("OPENAI_API_KEY")
    base_url = _get_secret("OPENAI_BASE_URL") or "https://api.openai.com/v1"
    if api_key:
        return ProviderStatus(
            name="OpenAI-Compatible API",
            mode="Cloud",
            available=True,
            models=["gpt-4o-mini", "whisper-1", "custom-endpoint-model"],
            details=f"Configured via environment/secrets ({base_url})",
        )
    return ProviderStatus(
        name="OpenAI-Compatible API",
        mode="Cloud",
        available=False,
        models=[],
        details="OPENAI_API_KEY not set. Cloud LLM/Whisper calls disabled; local/manual modes active.",
    )


def check_local_whisper_status() -> ProviderStatus:
    """Check if faster-whisper or openai-whisper is installed locally (without loading weights)."""
    has_fw = importlib.util.find_spec("faster_whisper") is not None
    has_w = importlib.util.find_spec("whisper") is not None
    if has_fw or has_w:
        pkg = "faster-whisper" if has_fw else "openai-whisper"
        return ProviderStatus(
            name=f"Local Whisper ({pkg})",
            mode="Local",
            available=True,
            models=["tiny", "base", "small"],
            details=f"{pkg} package installed (lazy-loaded on demand; small/tiny recommended for 8 GB RAM).",
        )
    return ProviderStatus(
        name="Local Whisper ASR",
        mode="Local",
        available=False,
        models=[],
        details="faster-whisper / whisper not installed. Use manual transcript input or OpenAI Whisper API.",
    )


def check_transformers_status() -> ProviderStatus:
    """Check if Hugging Face transformers is installed locally (lazy-loaded, no auto-download)."""
    has_tf = importlib.util.find_spec("transformers") is not None
    has_torch = importlib.util.find_spec("torch") is not None
    if has_tf and has_torch:
        return ProviderStatus(
            name="Hugging Face Transformers",
            mode="Local",
            available=True,
            models=["xlm-roberta-base (lazy)", "ai4bharat/indic-bert (lazy)"],
            details="Installed locally. Models are lazy-loaded only when explicitly triggered.",
        )
    return ProviderStatus(
        name="Hugging Face Transformers",
        mode="Local",
        available=False,
        models=[],
        details="transformers/torch not installed. Classical ML (TF-IDF + LogReg) and rule engines active.",
    )


def get_all_provider_statuses() -> list[ProviderStatus]:
    """Return status summary for all supported providers."""
    return [
        ProviderStatus(
            name="MASS Lab Local Evaluation Engines",
            mode="Built-in",
            available=True,
            models=["Exact WER/CER", "WAV VAD + Diarisation", "Bilingual TF-IDF + Rules", "Safety/PII/Guardrails"],
            details="Always available offline with zero external API keys or GPU required.",
        ),
        check_ollama_status(),
        check_openai_compatible_status(),
        check_local_whisper_status(),
        check_transformers_status(),
    ]


def run_llm_prompt(
    provider: str,
    model_name: str,
    prompt_text: str,
    system_prompt: str = "You are a helpful, safe, and concise assistant.",
) -> dict[str, Any]:
    """Execute a controlled prompt against Ollama or OpenAI-compatible API if available."""
    if provider == "Ollama (Local)":
        url = (_get_secret("OLLAMA_BASE_URL") or "http://localhost:11434").rstrip("/")
        try:
            resp = requests.post(
                f"{url}/api/chat",
                json={
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt_text},
                    ],
                    "stream": False,
                },
                timeout=25,
            )
            resp.raise_for_status()
            content = resp.json().get("message", {}).get("content", "")
            return {"ok": True, "provider": provider, "model": model_name, "response": content}
        except Exception as exc:
            return {"ok": False, "provider": provider, "model": model_name, "error": str(exc)}

    if provider == "OpenAI-Compatible API":
        api_key = _get_secret("OPENAI_API_KEY")
        base_url = _get_secret("OPENAI_BASE_URL")
        if not api_key:
            return {"ok": False, "provider": provider, "model": model_name, "error": "OPENAI_API_KEY is not configured."}
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
            res = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt_text},
                ],
                temperature=0.2,
                max_tokens=400,
            )
            content = res.choices[0].message.content or ""
            return {"ok": True, "provider": provider, "model": model_name, "response": content}
        except Exception as exc:
            return {"ok": False, "provider": provider, "model": model_name, "error": str(exc)}

    return {
        "ok": False,
        "provider": provider,
        "model": model_name,
        "error": f"Provider '{provider}' does not support live LLM generation or is unavailable.",
    }


def transcribe_audio_with_provider(
    audio_path: Path, provider: str, model_name: str = "whisper-1", language: str | None = None
) -> dict[str, Any]:
    """Transcribe an audio file using a configured ASR provider without faking ASR output."""
    if provider == "OpenAI-Compatible API":
        api_key = _get_secret("OPENAI_API_KEY")
        base_url = _get_secret("OPENAI_BASE_URL")
        if not api_key:
            return {"ok": False, "error": "OPENAI_API_KEY is not configured. Supply a manual transcript below."}
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
            with open(audio_path, "rb") as f:
                kwargs: dict[str, Any] = {"model": model_name, "file": f}
                if language and language in ("hi", "en"):
                    kwargs["language"] = language
                res = client.audio.transcriptions.create(**kwargs)
            return {"ok": True, "provider": provider, "model": model_name, "text": res.text}
        except Exception as exc:
            return {"ok": False, "error": f"OpenAI ASR call failed: {exc}"}

    if provider.startswith("Local Whisper"):
        if importlib.util.find_spec("faster_whisper") is not None:
            try:
                from faster_whisper import WhisperModel

                model = WhisperModel(model_name or "tiny", device="cpu", compute_type="int8")
                segments, info = model.transcribe(str(audio_path), language=language if language in ("hi", "en") else None)
                seg_list = [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()} for s in segments]
                full_text = " ".join(s["text"] for s in seg_list).strip()
                return {
                    "ok": True,
                    "provider": provider,
                    "model": f"faster-whisper-{model_name}",
                    "text": full_text,
                    "segments": seg_list,
                    "detected_language": getattr(info, "language", language),
                }
            except Exception as exc:
                return {"ok": False, "error": f"Local faster-whisper failed: {exc}"}
        return {"ok": False, "error": "Local Whisper package not installed. Supply a manual transcript for evaluation."}

    return {
        "ok": False,
        "error": f"ASR provider '{provider}' is unavailable. Please supply a manual transcript to evaluate WER/CER and alignment.",
    }
