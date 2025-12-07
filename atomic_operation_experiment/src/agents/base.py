"""
Base agent class for all pipeline agents.
Provides common functionality for LLM calls, logging, error handling, and state management.
"""

import json
import logging
import time
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Type, TypeVar
from functools import wraps
from dataclasses import dataclass

# Optional OpenAI import
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OpenAI = None
    OPENAI_AVAILABLE = False

from src.config import Config, DEFAULT_CONFIG, ModelTier


T = TypeVar('T')


@dataclass
class AgentResponse:
    """Standard response from an agent."""
    success: bool
    data: Dict[str, Any]
    error: Optional[str] = None
    model_used: Optional[str] = None
    tokens_used: Optional[int] = None
    latency_ms: Optional[float] = None


def retry_on_failure(max_retries: int = 3, delay: float = 1.0):
    """Decorator for retrying failed operations."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_error = None
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_error = e
                    if attempt < max_retries - 1:
                        time.sleep(delay * (attempt + 1))
                        logging.warning(f"Retry {attempt + 1}/{max_retries} for {func.__name__}: {e}")
            raise last_error
        return wrapper
    return decorator


class BaseAgent(ABC):
    """
    Base class for all agents in the text-to-SQL pipeline.

    Provides:
    - LLM call infrastructure with OpenAI
    - Structured logging
    - Error handling with retries
    - State management helpers
    - Response parsing utilities
    """

    def __init__(
        self,
        config: Config = None,
        task_type: str = None,
        logger: logging.Logger = None
    ):
        """
        Initialize the agent.

        Args:
            config: Pipeline configuration
            task_type: Type of task (for model selection)
            logger: Optional logger instance
        """
        self.config = config or DEFAULT_CONFIG
        self.task_type = task_type or self.__class__.__name__.lower()
        self.logger = logger or logging.getLogger(self.__class__.__name__)

        # Initialize OpenAI client
        self.client = None
        if OPENAI_AVAILABLE and self.config.openai_api_key:
            self.client = OpenAI(api_key=self.config.openai_api_key)

    @property
    def default_model(self) -> str:
        """Get the default model for this agent's task type."""
        return self.config.model.get_model_for_task(self.task_type)

    @abstractmethod
    def process(self, state: Dict[str, Any]) -> AgentResponse:
        """
        Process the state and return results.

        Args:
            state: Current pipeline state

        Returns:
            AgentResponse with results or error
        """
        pass

    @abstractmethod
    def get_state_updates(self, response: AgentResponse) -> Dict[str, Any]:
        """
        Convert agent response to state updates.

        Args:
            response: Agent response

        Returns:
            Dictionary of state keys to update
        """
        pass

    def __call__(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute the agent as a LangGraph node.

        Args:
            state: Current pipeline state

        Returns:
            Updated state dictionary
        """
        self.logger.info(f"Executing {self.__class__.__name__}")
        start_time = time.time()

        try:
            response = self.process(state)

            if response.success:
                updates = self.get_state_updates(response)
                self.logger.info(f"{self.__class__.__name__} completed successfully")
                return updates
            else:
                self.logger.error(f"{self.__class__.__name__} failed: {response.error}")
                return {
                    "errors": state.get("errors", []) + [{
                        "agent": self.__class__.__name__,
                        "error": response.error,
                        "timestamp": time.time()
                    }]
                }
        except Exception as e:
            self.logger.exception(f"{self.__class__.__name__} raised exception")
            return {
                "errors": state.get("errors", []) + [{
                    "agent": self.__class__.__name__,
                    "error": str(e),
                    "timestamp": time.time()
                }]
            }
        finally:
            elapsed = (time.time() - start_time) * 1000
            self.logger.debug(f"{self.__class__.__name__} took {elapsed:.2f}ms")

    @retry_on_failure(max_retries=3, delay=1.0)
    def call_llm(
        self,
        messages: List[Dict[str, str]],
        model: str = None,
        temperature: float = None,
        response_format: Optional[Dict[str, str]] = None,
        max_tokens: int = 4096
    ) -> Dict[str, Any]:
        """
        Make a call to the OpenAI API.

        Args:
            messages: List of message dicts with 'role' and 'content'
            model: Model to use (defaults to agent's default)
            temperature: Temperature setting
            response_format: Optional response format (e.g., {"type": "json_object"})
            max_tokens: Maximum tokens in response

        Returns:
            Parsed response content
        """
        if not self.client:
            raise RuntimeError("OpenAI client not initialized. Set OPENAI_API_KEY.")

        model = model or self.default_model
        temperature = temperature if temperature is not None else self.config.model.temperature

        self.logger.debug(f"Calling LLM: model={model}, messages={len(messages)}")

        kwargs = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        if response_format:
            kwargs["response_format"] = response_format

        start_time = time.time()
        response = self.client.chat.completions.create(**kwargs)
        latency = (time.time() - start_time) * 1000

        content = response.choices[0].message.content
        tokens_used = response.usage.total_tokens if response.usage else None

        self.logger.debug(f"LLM response: {latency:.2f}ms, {tokens_used} tokens")

        return {
            "content": content,
            "model": model,
            "tokens_used": tokens_used,
            "latency_ms": latency
        }

    def call_llm_json(
        self,
        messages: List[Dict[str, str]],
        model: str = None,
        temperature: float = None,
        max_tokens: int = 4096
    ) -> Dict[str, Any]:
        """
        Make a call to the OpenAI API expecting JSON response.

        Args:
            messages: List of message dicts
            model: Model to use
            temperature: Temperature setting
            max_tokens: Maximum tokens

        Returns:
            Parsed JSON response
        """
        response = self.call_llm(
            messages=messages,
            model=model,
            temperature=temperature,
            response_format={"type": "json_object"},
            max_tokens=max_tokens
        )

        try:
            parsed = json.loads(response["content"])
            response["parsed"] = parsed
            return response
        except json.JSONDecodeError as e:
            self.logger.error(f"Failed to parse JSON response: {e}")
            self.logger.debug(f"Raw content: {response['content']}")
            raise ValueError(f"Invalid JSON response: {e}")

    def parse_json_safe(self, content: str) -> Optional[Dict[str, Any]]:
        """
        Safely parse JSON from a string, handling common issues.

        Args:
            content: String that may contain JSON

        Returns:
            Parsed JSON or None if parsing fails
        """
        # Try direct parse first
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass

        # Try to extract JSON from markdown code blocks
        import re
        json_pattern = r'```(?:json)?\s*([\s\S]*?)```'
        matches = re.findall(json_pattern, content)

        for match in matches:
            try:
                return json.loads(match.strip())
            except json.JSONDecodeError:
                continue

        # Try to find JSON object or array
        for start, end in [('{', '}'), ('[', ']')]:
            start_idx = content.find(start)
            if start_idx == -1:
                continue

            depth = 0
            for i, char in enumerate(content[start_idx:], start_idx):
                if char == start:
                    depth += 1
                elif char == end:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(content[start_idx:i+1])
                        except json.JSONDecodeError:
                            break

        return None

    def create_system_prompt(self, task_description: str, output_format: str = None) -> str:
        """
        Create a standardized system prompt.

        Args:
            task_description: Description of the task
            output_format: Expected output format description

        Returns:
            Formatted system prompt
        """
        prompt = f"""You are a specialized agent in a text-to-SQL pipeline.

TASK:
{task_description}

INSTRUCTIONS:
- Be precise and accurate
- Follow the output format exactly
- If uncertain, indicate confidence level
- Do not make assumptions beyond provided context
"""

        if output_format:
            prompt += f"""
OUTPUT FORMAT:
{output_format}
"""

        return prompt

    def validate_state_requirements(self, state: Dict[str, Any], required_keys: List[str]) -> Optional[str]:
        """
        Validate that required state keys are present.

        Args:
            state: Current state
            required_keys: List of required keys

        Returns:
            Error message if validation fails, None if successful
        """
        missing = [key for key in required_keys if key not in state or state[key] is None]
        if missing:
            return f"Missing required state keys: {', '.join(missing)}"
        return None


class StatelessAgent(BaseAgent):
    """
    Base class for agents that don't use LLM calls.
    These are typically data loading or transformation agents.
    """

    def call_llm(self, *args, **kwargs):
        """Stateless agents don't use LLM calls."""
        raise NotImplementedError("StatelessAgent does not support LLM calls")

    def call_llm_json(self, *args, **kwargs):
        """Stateless agents don't use LLM calls."""
        raise NotImplementedError("StatelessAgent does not support LLM calls")


class LLMAgent(BaseAgent):
    """
    Base class for agents that use LLM calls.
    Provides additional utilities for prompt construction and response parsing.
    """

    def __init__(
        self,
        config: Config = None,
        task_type: str = None,
        logger: logging.Logger = None,
        system_prompt: str = None
    ):
        """
        Initialize the LLM agent.

        Args:
            config: Pipeline configuration
            task_type: Type of task (for model selection)
            logger: Optional logger instance
            system_prompt: Base system prompt for this agent
        """
        super().__init__(config, task_type, logger)
        self._system_prompt = system_prompt

    @property
    def system_prompt(self) -> str:
        """Get the system prompt for this agent."""
        return self._system_prompt or self.create_system_prompt("Process the input.")

    def create_messages(
        self,
        user_content: str,
        system_content: str = None,
        examples: List[Dict[str, str]] = None
    ) -> List[Dict[str, str]]:
        """
        Create a message list for LLM call.

        Args:
            user_content: User message content
            system_content: System message (uses default if not provided)
            examples: Optional list of example exchanges

        Returns:
            List of message dicts
        """
        messages = [
            {"role": "system", "content": system_content or self.system_prompt}
        ]

        if examples:
            for example in examples:
                if "user" in example:
                    messages.append({"role": "user", "content": example["user"]})
                if "assistant" in example:
                    messages.append({"role": "assistant", "content": example["assistant"]})

        messages.append({"role": "user", "content": user_content})

        return messages
