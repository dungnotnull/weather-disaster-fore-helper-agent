"""
Unified LLM client: Claude (primary) → OpenAI (fallback) → Ollama (offline).
Supports streaming, retry with exponential backoff, and cost tracking.
"""
import asyncio
import logging
import time
from typing import AsyncGenerator, Optional

logger = logging.getLogger(__name__)

COST_PER_1K = {
    "claude-opus-4-8":         {"input": 0.015,  "output": 0.075},
    "claude-sonnet-4-6":       {"input": 0.003,  "output": 0.015},
    "claude-haiku-4-5":        {"input": 0.00025,"output": 0.00125},
    "gpt-4o":                  {"input": 0.005,  "output": 0.015},
    "gpt-4o-mini":             {"input": 0.00015,"output": 0.0006},
    "gpt-3.5-turbo":           {"input": 0.0005, "output": 0.0015},
    "ollama":                  {"input": 0.0,    "output": 0.0},
}


class UnifiedLLMClient:
    """Unified LLM client with Claude → OpenAI → Ollama fallback chain."""

    def __init__(self, config: dict, memory=None):
        self.config = config
        self.memory = memory
        self.last_provider = "none"
        self._provider_chain = self._build_chain()

    def _build_chain(self) -> list:
        import os
        if os.getenv("PRIVACY_MODE", "").lower() == "true":
            return ["ollama"]
        chain = self.config.get("fallback_chain", ["claude", "openai", "ollama"])
        return chain

    async def complete(self, prompt: str, max_tokens: int = 2048, temperature: float = 0.2) -> str:
        """Complete a prompt using the first available provider in the chain."""
        for provider in self._provider_chain:
            try:
                result = await self._call_with_retry(provider, prompt, max_tokens, temperature)
                self.last_provider = provider
                return result
            except Exception as exc:
                logger.warning("Provider %s failed: %s", provider, exc)
                continue
        raise RuntimeError("All LLM providers exhausted. Check API keys and connectivity.")

    async def _call_with_retry(self, provider: str, prompt: str, max_tokens: int, temperature: float) -> str:
        max_retries = self.config.get("max_retries", 3)
        delay = self.config.get("retry_delay_seconds", 1.0)
        for attempt in range(max_retries):
            try:
                start = time.monotonic()
                if provider == "claude":
                    text = await self._call_claude(prompt, max_tokens, temperature)
                elif provider == "openai":
                    text = await self._call_openai(prompt, max_tokens, temperature)
                elif provider == "ollama":
                    text = await self._call_ollama(prompt, max_tokens, temperature)
                else:
                    raise ValueError(f"Unknown provider: {provider}")

                latency_ms = (time.monotonic() - start) * 1000
                self._log_cost(provider, prompt, text)
                return text
            except Exception as exc:
                if attempt < max_retries - 1:
                    await asyncio.sleep(delay * (2 ** attempt))
                else:
                    raise

    async def _call_claude(self, prompt: str, max_tokens: int, temperature: float) -> str:
        import os
        import anthropic
        api_key = os.getenv("ANTHROPIC_API_KEY", self.config.get("anthropic_api_key", ""))
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY not set")
        model = os.getenv("CLAUDE_MODEL", self.config.get("claude_model", "claude-opus-4-8"))
        client = anthropic.AsyncAnthropic(api_key=api_key)
        msg = await client.messages.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text

    async def _call_openai(self, prompt: str, max_tokens: int, temperature: float) -> str:
        import os
        import openai
        api_key = os.getenv("OPENAI_API_KEY", self.config.get("openai_api_key", ""))
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set")
        model = os.getenv("OPENAI_MODEL", self.config.get("openai_model", "gpt-4o"))
        client = openai.AsyncOpenAI(api_key=api_key)
        resp = await client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content

    async def _call_ollama(self, prompt: str, max_tokens: int, temperature: float) -> str:
        import os
        import aiohttp
        base_url = os.getenv("OLLAMA_BASE_URL", self.config.get("ollama_base_url", "http://localhost:11434"))
        model = os.getenv("OLLAMA_MODEL", self.config.get("ollama_model", "llama3"))
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        async with aiohttp.ClientSession() as session:
            async with session.post(f"{base_url}/api/generate", json=payload, timeout=aiohttp.ClientTimeout(total=120)) as resp:
                resp.raise_for_status()
                data = await resp.json()
        return data.get("response", "")

    async def stream(self, prompt: str, max_tokens: int = 2048) -> AsyncGenerator[str, None]:
        """Stream completion tokens (Claude only; fallback to complete())."""
        import os
        provider = self._provider_chain[0]
        if provider == "claude":
            import anthropic
            api_key = os.getenv("ANTHROPIC_API_KEY", "")
            if not api_key:
                text = await self.complete(prompt, max_tokens)
                yield text
                return
            model = os.getenv("CLAUDE_MODEL", self.config.get("claude_model", "claude-opus-4-8"))
            client = anthropic.AsyncAnthropic(api_key=api_key)
            async with client.messages.stream(
                model=model,
                max_tokens=max_tokens,
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                async for text in stream.text_stream:
                    yield text
        else:
            text = await self.complete(prompt, max_tokens)
            yield text

    def _log_cost(self, provider: str, prompt: str, response: str):
        if not self.memory:
            return
        model_key = {
            "claude": self.config.get("claude_model", "claude-opus-4-8"),
            "openai": self.config.get("openai_model", "gpt-4o"),
            "ollama": "ollama",
        }.get(provider, provider)
        rates = COST_PER_1K.get(model_key, {"input": 0.0, "output": 0.0})
        # Rough token count: ~4 chars per token
        input_tokens = len(prompt) // 4
        output_tokens = len(response) // 4
        cost = (input_tokens * rates["input"] + output_tokens * rates["output"]) / 1000
        try:
            self.memory.log_llm_cost(
                provider=provider,
                model=model_key,
                task="forecast",
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=cost,
            )
        except Exception:
            pass

    def complete_sync(self, prompt: str, max_tokens: int = 2048) -> str:
        """Synchronous wrapper for complete()."""
        return asyncio.run(self.complete(prompt, max_tokens))
