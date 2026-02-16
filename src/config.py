"""Configuration for the agent."""

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    """Agent configuration."""
    
    # We only care about LLM config now
    llm_model: str = "llama3.2:3b"
    ollama_base_url: str = "http://localhost:11434"
    temperature: float = 0.1
    
    def __post_init__(self) -> None:
        # Simple env var override
        self.llm_model = os.getenv("LLM_MODEL", self.llm_model)
        self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", self.ollama_base_url)
        self.temperature = float(os.getenv("TEMPERATURE", self.temperature))
