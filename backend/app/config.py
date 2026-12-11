"""Application configuration loaded from environment / .env with automatic mtime reload."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_FILE_PATH = Path(__file__).resolve().parents[1] / ".env"

# Used when CORS_ORIGINS is unset or empty: the Docker web app and the Vite dev servers.
DEFAULT_CORS_ORIGINS = (
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:5174",
    "http://127.0.0.1:5174",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: str = ""
    gemini_api_key: str = ""
    groq_asr_model: str = "whisper-large-v3-turbo"
    groq_llm_model: str = "openai/gpt-oss-20b"
    gemini_llm_model: str = "gemini-3.5-flash-lite"  # 2.5-flash-lite is retired for new keys

    database_url: str = "sqlite:///./goldenhour.db"
    # Empty / unset = DEFAULT_CORS_ORIGINS (explicit local origins, never "*")
    cors_origins: str = ""
    supabase_url: str = ""
    supabase_anon_key: str = ""
    admin_user_emails: str = ""
    request_timeout_sec: float = 12.0  # legacy; kept for older .env files
    # Per-provider budgets. Worst case (every provider times out once) stays under the phone's
    # 30 s upload limit: ASR 8 + 8 (Groq, Gemini) + extraction 6 + 6 (Groq, Gemini) = 28 s.
    asr_timeout_sec: float = 8.0
    llm_timeout_sec: float = 6.0

    # Local LLM through Ollama's OpenAI-compatible API (docker-compose.local-ai.yml sets this).
    # Empty = not used. Tried after Groq / Gemini, before the rule-based fallback.
    ollama_base_url: str = ""
    ollama_model: str = "qwen2.5:3b"
    # CPU-only inference: ~13 s per extraction on an M2 inside Docker, so allow plenty of headroom.
    ollama_timeout_sec: float = 90.0

    # Two-way conversation voice clips: stored as <media_dir>/<case_id>/<message_id>.<ext>
    # (Docker: /data/audio on the named volume).
    media_dir: str = "./data/audio"
    max_audio_mb: float = 10.0
    # Copilot: False = rule-based suggestions only, even when cloud / local LLMs are configured
    copilot_llm_enabled: bool = True

    enable_local_asr_fallback: bool = False
    # Secret in the SMS gateway URL (/api/sms/webhook?token=...). Empty = webhook switched off.
    sms_webhook_token: str = ""
    local_whisper_model: str = "small"
    mock_ai_fallback: bool = False
    # Demo sign-in ("Continue as EMT / ER" without an account), for judges and local runs without
    # Supabase. "auto" = on only while Supabase auth is not configured; "on" / "off" force it.
    demo_mode: str = "auto"

    @property
    def supabase_configured(self) -> bool:
        url = self.supabase_url.strip()
        key = self.supabase_anon_key.strip()
        return bool(url and key) and "your-project" not in url and not key.startswith("your-")

    @property
    def local_llm_configured(self) -> bool:
        return bool(self.ollama_base_url.strip())

    @property
    def demo_auth_enabled(self) -> bool:
        mode = self.demo_mode.strip().lower()
        if mode in ("on", "true", "1"):
            return True
        if mode in ("off", "false", "0"):
            return False
        return not self.supabase_configured

    @property
    def cors_origin_list(self) -> list[str]:
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        return origins or list(DEFAULT_CORS_ORIGINS)

    @property
    def cors_allow_credentials(self) -> bool:
        """Browsers reject credentialed responses for a wildcard origin, and pairing the two would
        let any site make authenticated requests: credentials are off whenever "*" is configured."""
        return "*" not in self.cors_origin_list

    @property
    def max_audio_bytes(self) -> int:
        return int(self.max_audio_mb * 1024 * 1024)

    @property
    def admin_email_list(self) -> set[str]:
        return {email.strip().lower() for email in self.admin_user_emails.split(",") if email.strip()}


_cached_settings: Settings | None = None
_cached_mtime: float | None = None


def get_settings() -> Settings:
    """Return Settings, automatically reloading if backend/.env is modified."""
    global _cached_settings, _cached_mtime
    current_mtime = ENV_FILE_PATH.stat().st_mtime if ENV_FILE_PATH.exists() else None
    if _cached_settings is None or current_mtime != _cached_mtime:
        _cached_settings = Settings()
        _cached_mtime = current_mtime
    return _cached_settings


# Keep cache_clear compatibility for tests
def _cache_clear() -> None:
    global _cached_settings, _cached_mtime
    _cached_settings = None
    _cached_mtime = None


get_settings.cache_clear = _cache_clear  # type: ignore[attr-defined]
