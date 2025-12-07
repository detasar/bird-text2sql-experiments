"""LLM client abstraction for text-to-SQL generation.

Supports OpenAI and Anthropic APIs with a unified interface.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()


@dataclass
class LLMResponse:
    """Response from LLM."""

    content: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    @property
    def sql(self) -> str:
        """Extract SQL from response content."""
        content = self.content.strip()

        # Try to extract from code blocks
        if "```sql" in content:
            start = content.find("```sql") + 6
            end = content.find("```", start)
            if end != -1:
                return content[start:end].strip()

        if "```" in content:
            start = content.find("```") + 3
            end = content.find("```", start)
            if end != -1:
                return content[start:end].strip()

        # Return as-is if no code blocks
        return content


class BaseLLMClient(ABC):
    """Abstract base class for LLM clients."""

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        """Generate response from prompt.

        Args:
            prompt: User prompt.
            system_prompt: Optional system prompt.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens to generate.

        Returns:
            LLMResponse object.
        """
        pass

    @abstractmethod
    def get_model_name(self) -> str:
        """Get model name."""
        pass


class OpenAIClient(BaseLLMClient):
    """OpenAI API client."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
    ):
        """Initialize OpenAI client.

        Args:
            model: Model to use (default: gpt-4o-mini).
            api_key: API key (defaults to OPENAI_API_KEY env var).
        """
        from openai import OpenAI

        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")

        if not self.api_key:
            raise ValueError("OpenAI API key not provided")

        self.client = OpenAI(api_key=self.api_key)

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        """Generate response using OpenAI API with retry logic."""
        import time

        messages: List[dict] = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        messages.append({"role": "user", "content": prompt})

        # Retry with exponential backoff for rate limits
        max_retries = 5
        base_delay = 1.0

        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )

                usage = response.usage
                return LLMResponse(
                    content=response.choices[0].message.content or "",
                    model=self.model,
                    input_tokens=usage.prompt_tokens if usage else 0,
                    output_tokens=usage.completion_tokens if usage else 0,
                    total_tokens=usage.total_tokens if usage else 0,
                )
            except Exception as e:
                error_str = str(e)
                if "rate_limit" in error_str.lower() or "429" in error_str:
                    delay = base_delay * (2 ** attempt)
                    time.sleep(delay)
                    continue
                else:
                    raise

        raise RuntimeError(f"Max retries ({max_retries}) exceeded for OpenAI API")

    def get_model_name(self) -> str:
        """Get model name."""
        return self.model


class AnthropicClient(BaseLLMClient):
    """Anthropic Claude API client."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        api_key: Optional[str] = None,
    ):
        """Initialize Anthropic client.

        Args:
            model: Model to use.
            api_key: API key (defaults to ANTHROPIC_API_KEY env var).
        """
        import anthropic

        self.model = model
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")

        if not self.api_key:
            raise ValueError("Anthropic API key not provided")

        self.client = anthropic.Anthropic(api_key=self.api_key)

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> LLMResponse:
        """Generate response using Anthropic API."""
        kwargs = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }

        if system_prompt:
            kwargs["system"] = system_prompt

        response = self.client.messages.create(**kwargs)

        return LLMResponse(
            content=response.content[0].text if response.content else "",
            model=self.model,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            total_tokens=response.usage.input_tokens + response.usage.output_tokens,
        )

    def get_model_name(self) -> str:
        """Get model name."""
        return self.model


def get_llm_client(
    provider: str = "openai",
    model: Optional[str] = None,
    api_key: Optional[str] = None,
) -> BaseLLMClient:
    """Factory function to get LLM client.

    Args:
        provider: Provider name ('openai' or 'anthropic').
        model: Model name (uses default if not specified).
        api_key: API key (uses env var if not specified).

    Returns:
        LLM client instance.

    Raises:
        ValueError: If provider is not supported.
    """
    if provider == "openai":
        return OpenAIClient(model=model or "gpt-4o-mini", api_key=api_key)
    elif provider == "anthropic":
        return AnthropicClient(model=model or "claude-sonnet-4-20250514", api_key=api_key)
    else:
        raise ValueError(f"Unknown provider: {provider}")


if __name__ == "__main__":
    from rich.console import Console
    from rich.panel import Panel

    console = Console()

    # Quick test with OpenAI
    console.print("\n[bold]Testing LLM Client...[/bold]\n")

    try:
        client = get_llm_client("openai", model="gpt-4o-mini")
        console.print(f"[green]Client initialized:[/green] {client.get_model_name()}")

        # Simple test
        response = client.generate(
            prompt="Write a simple SQL query to select all columns from a table called 'users'.",
            temperature=0.0,
            max_tokens=100,
        )

        console.print(Panel(
            f"[cyan]Content:[/cyan]\n{response.content}\n\n"
            f"[dim]Tokens: {response.input_tokens} in, {response.output_tokens} out[/dim]",
            title="Response"
        ))

        console.print(f"\n[green]Extracted SQL:[/green] {response.sql}")

    except Exception as e:
        console.print(f"[red]Error:[/red] {e}")
