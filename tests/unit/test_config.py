"""Unit tests for configuration module."""

import os
from unittest.mock import patch

from src.config import Settings


class TestSettings:
    """Tests for Settings configuration."""

    @patch.dict(
        os.environ,
        {
            "LLM_MODEL": "mistral:latest",
            "OLLAMA_BASE_URL": "http://test-host:11434",
            "TEMPERATURE": "0.5",
        },
    )
    def test_settings_from_env(self):
        settings = Settings()
        assert settings.llm_model == "mistral:latest"
        assert settings.ollama_base_url == "http://test-host:11434"
        assert settings.temperature == 0.5 

    @patch.dict(os.environ, {}, clear=True)
    def test_default_values(self):
        settings = Settings()
        assert settings.llm_model == "llama3.2:3b"
        assert settings.ollama_base_url == "http://localhost:11434"
        assert settings.temperature == 0.1
