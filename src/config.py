"""Configuration for the agent."""

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

load_dotenv()


class AgentMode(Enum):
    OFFLINE = "offline"
    ONLINE = "online"


def _get_str_env_or_yaml(env_key: str, yaml_val: Any, default: str) -> str:
    """Get string value from env var, then yaml, then default."""
    env_val = os.getenv(env_key)
    if env_val is not None:
        return env_val
    if yaml_val is not None:
        return str(yaml_val)
    return default


def _get_int_env_or_yaml(env_key: str, yaml_val: Any, default: int) -> int:
    """Get int value from env var, then yaml, then default."""
    env_val = os.getenv(env_key)
    if env_val is not None:
        return int(env_val)
    if yaml_val is not None:
        return int(yaml_val)
    return default


def _get_float_env_or_yaml(env_key: str, yaml_val: Any, default: float) -> float:
    """Get float value from env var, then yaml, then default."""
    env_val = os.getenv(env_key)
    if env_val is not None:
        return float(env_val)
    if yaml_val is not None:
        return float(yaml_val)
    return default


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
