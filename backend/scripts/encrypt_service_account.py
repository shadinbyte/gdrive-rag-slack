#!/usr/bin/env python3
"""
One-time utility: Fernet-encrypt a plaintext Google service account JSON
file, for use with SERVICE_ACCOUNT_ENCRYPTED=true.

A CLI script rather than an HTTP endpoint on purpose: encrypting key
material is a one-off operator action, not something that should be
reachable over the network even behind admin auth.

Usage:
    # Generate a key once, put it in .env as FERNET_KEY:
    python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"

    # Then encrypt the file:
    uv run python scripts/encrypt_service_account.py \\
        service-account.json service-account.json.enc

    # Update .env:
    #   GOOGLE_SERVICE_ACCOUNT_JSON=./service-account.json.enc
    #   SERVICE_ACCOUNT_ENCRYPTED=true
    #   FERNET_KEY=<the key you generated above>

    # Then delete the original plaintext file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="Path to the plaintext service account JSON")
    parser.add_argument("output", type=Path, help="Path to write the encrypted file to")
    parser.add_argument(
        "--key",
        default=os.environ.get("FERNET_KEY"),
        help="Fernet key (defaults to $FERNET_KEY). Generate one with "
        "`python -c \"from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())\"`",
    )
    args = parser.parse_args()

    if not args.key:
        print("Error: no Fernet key provided (--key or $FERNET_KEY)", file=sys.stderr)
        return 1

    if not args.input.exists():
        print(f"Error: {args.input} does not exist", file=sys.stderr)
        return 1

    raw = args.input.read_bytes()
    try:
        json.loads(raw)
    except json.JSONDecodeError:
        print(f"Warning: {args.input} does not look like valid JSON - encrypting it anyway.", file=sys.stderr)

    fernet = Fernet(args.key.encode() if isinstance(args.key, str) else args.key)
    encrypted = fernet.encrypt(raw)
    args.output.write_bytes(encrypted)

    # Sanity check: immediately decrypt and confirm round-trip integrity
    # before telling the operator it's safe to delete the plaintext original.
    try:
        decrypted = fernet.decrypt(args.output.read_bytes())
        assert decrypted == raw
    except (InvalidToken, AssertionError) as e:
        print(f"Error: round-trip verification failed ({e}) - NOT deleting anything.", file=sys.stderr)
        return 1

    print(f"Encrypted {args.input} -> {args.output} (round-trip verified).")
    print("Update your .env:")
    print(f"  GOOGLE_SERVICE_ACCOUNT_JSON={args.output}")
    print("  SERVICE_ACCOUNT_ENCRYPTED=true")
    print("Then delete the original plaintext file once you've confirmed the app starts correctly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
