"""
Centralised configuration — reads from environment / .env file.
All modules import `settings` from here; never read os.environ directly.
"""
from functools import lru_cache
from typing import List

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # LLM providers
    anthropic_api_key: str = ""
    openai_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"

    # Defaults
    default_provider: str = "ollama"
    default_model: str = "phi3"
    default_temperature: float = 0.7
    default_max_tokens: int = 4096

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "info"
    cors_origins: List[str] = ["*"]

    # Storage
    data_dir: str = "./data"
    chroma_dir: str = "./data/chroma"
    sessions_dir: str = "./data/sessions"

    # Tools
    code_execution_timeout: int = 30
    max_file_size_mb: int = 50

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_origins(cls, v):
        if isinstance(v, str):
            import json
            try:
                return json.loads(v)
            except Exception:
                return [o.strip() for o in v.split(",")]
        return v

    @property
    def api_key_for(self) -> dict:
        return {
            "anthropic": self.anthropic_api_key,
            "openai": self.openai_api_key,
        }


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
