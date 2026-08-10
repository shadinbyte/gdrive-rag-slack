"""Fernet encryption helpers for secrets at rest."""

from __future__ import annotations

import logging
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

from app.config import get_settings

logger = logging.getLogger(__name__)


def get_fernet() -> Fernet | None:
    """Return a Fernet instance if FERNET_KEY is configured."""
    settings = get_settings()
    if not settings.fernet_key:
        return None
    try:
        return Fernet(settings.fernet_key.encode() if isinstance(settings.fernet_key, str) else settings.fernet_key)
    except Exception as e:
        logger.error("Invalid FERNET_KEY: %s", e)
        return None


def encrypt_bytes(data: bytes) -> bytes:
    f = get_fernet()
    if f is None:
        return data
    return f.encrypt(data)


def decrypt_bytes(token: bytes) -> bytes:
    f = get_fernet()
    if f is None:
        return token
    try:
        return f.decrypt(token)
    except InvalidToken as e:
        raise ValueError("Failed to decrypt data – invalid Fernet key or corrupted token") from e


def encrypt_file(src: Path, dest: Path) -> None:
    """Encrypt a file at rest."""
    data = src.read_bytes()
    dest.write_bytes(encrypt_bytes(data))


def decrypt_file_to_bytes(path: Path) -> bytes:
    """Read and decrypt a file."""
    return decrypt_bytes(path.read_bytes())
