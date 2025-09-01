"""
LLM client capability mixin.
"""

import os
from typing import Any, Protocol, runtime_checkable

import instructor
from dotenv import load_dotenv
from openai import OpenAI


@runtime_checkable
class HasLLMClient(Protocol):
    """Capability for steps that use LLM."""

    def get_llm_client(self) -> Any: ...
    def configure_llm(self, **kwargs) -> None: ...


class LLMClientMixin:
    """Concrete implementation of LLM capability."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._client = None
        self._llm_config = {}

    def get_llm_client(self):
        """Get or create LLM client with instructor."""
        if self._client is None:
            self._client = self._create_client()
        return self._client

    def configure_llm(self, **kwargs) -> None:
        """Configure LLM client parameters."""
        self._llm_config.update(kwargs)
        # Reset client to pick up new config
        self._client = None

    def _create_client(self):
        """Create LLM client using instructor + OpenAI."""
        load_dotenv()

        # Create OpenAI client with configuration
        openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), **self._llm_config)

        # Use Instructor's built-in retry mechanisms
        return instructor.from_openai(openai_client)
