"""Application configuration using pydantic-settings."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # OpenRouter / Models
    openrouter_api_key: str = Field(default="", description="OpenRouter API key")
    llm_model: str = Field(default="openai/gpt-6-luna")
    llm_model_upgrade: str = Field(default="openai/gpt-6.1-sol")
    # GPT-6 family are reasoning models: hidden reasoning tokens count against
    # max_tokens, and Sol rejects sampling params such as temperature.
    llm_max_output_tokens: int = Field(
        default=4096, description="Completion budget, including hidden reasoning tokens"
    )
    llm_reasoning_effort: str = Field(
        default="low",
        description="OpenRouter reasoning.effort sent with every generation call",
    )
    embed_index_model: str = Field(default="voyageai/voyage-4-large")
    embed_query_model: str = Field(default="voyageai/voyage-4")
    rerank_model: str = Field(default="voyageai/rerank-2.5")
    openrouter_base_url: str = Field(default="https://openrouter.ai/api/v1")

    # Google Drive
    google_service_account_json: str = Field(
        default="./service-account.json",
        description="Path to service account JSON (will be Fernet-encrypted at rest in prod)",
    )
    google_drive_folder_id: str | None = Field(
        default=None, description="Target Drive folder / Shared Drive ID to index"
    )
    google_drive_channel_token: str = Field(
        default="", description="Token to verify Drive webhook calls"
    )
    google_drive_shared_drive_id: str | None = Field(
        default=None,
        description="Set only if google_drive_folder_id lives inside a Shared Drive. "
        "Scopes changes.watch/list to that drive; otherwise changes.list sees every "
        "file visible to the service account, which is fine as long as only the "
        "target folder tree is shared with it.",
    )
    drive_webhook_url: str = Field(
        default="",
        description="Publicly reachable HTTPS URL Google will POST change notifications to, "
        "e.g. https://yourapp.example.com/drive/webhook. Required to start a watch channel.",
    )
    drive_watch_max_expiration_seconds: int = Field(
        default=604800,
        description="Hard cap from Google: changes.watch() rejects expiration beyond 7 days "
        "(604800s) from now. files.watch() caps at 1 day instead - irrelevant here since we "
        "watch changes, not individual files. "
        "Source: https://developers.google.com/workspace/drive/api/guides/push",
    )
    drive_watch_renew_before_seconds: int = Field(
        default=86400,
        description="Renew the watch channel once it's within this many seconds of expiring "
        "(default: renew with 1 day of headroom against the 7-day cap).",
    )
    drive_watch_renewal_check_interval_hours: int = Field(
        default=6, description="How often the scheduler checks whether the watch channel needs renewal"
    )
    drive_folder_cache_ttl_seconds: int = Field(
        default=600,
        description="How long the recursive subfolder-ID set is cached before re-walking the tree. "
        "Needed because changes.list() returns file IDs + parents, not full paths, so incoming "
        "changes must be matched against the known folder tree to filter out unrelated files "
        "the service account can otherwise see.",
    )
    drive_sync_debounce_seconds: int = Field(
        default=120,
        description="Collapse rapid-fire webhook deliveries (Drive can send one per changed file) "
        "into a single re-index run this many seconds after the first one in a burst.",
    )
    scheduler_use_redis_jobstore: bool = Field(
        default=False,
        description="If true, APScheduler's job store lives in Redis instead of in-process memory, "
        "so the debounce mechanism (which depends on a shared job ID conflict) works correctly "
        "across multiple backend replicas, not just within one process. Verified directly: two "
        "independent BackgroundScheduler instances sharing a RedisJobStore correctly raise "
        "ConflictingIdError for the same job id. Leave false for a single-instance deployment "
        "(matches the current docker-compose.yml, which runs one backend container).",
    )

    # Slack
    slack_bot_token: str = Field(default="")
    slack_signing_secret: str = Field(default="")
    slack_event_dedup_ttl_seconds: int = Field(
        default=300, description="How long a Slack event_id is remembered to drop retried deliveries"
    )
    slack_answer_char_limit: int = Field(
        default=2500, description="Trim point before falling back to a threaded follow-up message"
    )
    slack_request_max_age_seconds: int = Field(
        default=300, description="Reject Slack requests whose timestamp is older than this (replay protection)"
    )
    escalation_mentions_json: str = Field(
        default="",
        description='Optional JSON mapping team tags to real Slack mentions, '
        'e.g. {"@hr-team": "<!subteam^S0123ABC>"}. Falls back to the plain tag if unset.',
    )
    escalation_default_tag: str = Field(
        default="@support-team",
        description="Team tag used for every escalation. Mapped through ESCALATION_MENTIONS_JSON.",
    )

    # Redis
    redis_url: str = Field(default="redis://redis:6379")

    # App settings
    confidence_threshold: float = Field(default=65.0)
    chroma_persist_dir: str = Field(default="./chroma_data")
    chunk_size: int = Field(default=1800)
    chunk_overlap: int = Field(default=180)

    # Security
    fernet_key: str | None = Field(
        default=None,
        description="Fernet key for encrypting secrets at rest. "
        "Generate with cryptography.fernet.Fernet.generate_key()",
    )
    admin_api_key: str = Field(
        default="",
        description="Required in the X-API-Key header for admin endpoints (/index, /reset, "
        "/drive/watch/start, /drive/sync). Empty disables auth entirely - fine for local dev "
        "behind a private network, but a startup warning is logged so this can't go unnoticed.",
    )
    service_account_encrypted: bool = Field(
        default=False,
        description="If true, GOOGLE_SERVICE_ACCOUNT_JSON is expected to be Fernet-encrypted "
        "(produce it with scripts/encrypt_service_account.py) and fernet_key must be set to "
        "decrypt it at load time. Default false keeps the existing plaintext-file behavior.",
    )
    rate_limit_enabled: bool = Field(default=True)
    rate_limit_query_per_minute: int = Field(
        default=30, description="Per-client-IP limit for /query and /retrieve"
    )
    rate_limit_admin_per_minute: int = Field(
        default=10, description="Per-client-IP limit for /index, /reset, /drive/watch/start, /drive/sync"
    )
    trusted_proxy_hops: int = Field(
        default=0,
        description="Number of reverse proxies in front of the app that append to X-Forwarded-For. "
        "0 uses the socket peer address. Set 1 behind a single Caddy/Nginx.",
    )
    rate_limit_slack_per_minute: int = Field(
        default=120,
        description="Per-client-IP limit for /slack/events. Generous: legitimate Slack retry "
        "storms shouldn't get blocked, this is defense-in-depth against abuse, not a throttle "
        "on normal usage.",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
