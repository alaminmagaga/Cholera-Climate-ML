from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CHOLERA_", env_file=".env", extra="ignore")

    app_name: str = "Nigeria Cholera Early-Warning Platform"
    environment: str = "development"
    research_mode: bool = True
    database_url: str = f"sqlite:///{(ROOT / 'platform/backend/cholera_platform.db').as_posix()}"
    cors_origins: str = "http://127.0.0.1:8017,http://localhost:8017,http://127.0.0.1:8000,http://localhost:8000"

    @property
    def allowed_origins(self) -> list[str]:
        return [value.strip() for value in self.cors_origins.split(",") if value.strip()]


settings = Settings()
