from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
import os


def _find_project_root() -> Path:
    configured_root = os.getenv("PROJECT_ROOT")
    if configured_root:
        return Path(configured_root).resolve()

    module_path = Path(__file__).resolve()
    for parent in module_path.parents:
        if (parent / "pyproject.toml").is_file():
            return parent

    return Path.cwd().resolve()

PROJECT_ROOT = _find_project_root()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        extra="ignore",
    )

    GEMINI_API_KEY: SecretStr | None = None
    OPENAI_API_KEY: SecretStr | None = None
    OPENROUTER_API_KEY: SecretStr | None = None
    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    CUSTOMER_URL: str = ""
    ASSISTANT_URL: str = ""
    CUSTOMER_MODEL_NAME: str = ""
    CUSTOMER_PORT: int = 8000
    ASSISTANT_MODEL_NAME: str = ""
    ASSISTANT_PORT: int = 8001
    QUOTE_SCHEMA_PATH: Path = PROJECT_ROOT / "data" / "quote_schema.json"


settings = Settings()
