"""Age encryption for biography files."""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

from config import AGE_KEY_PATH


class AgeEncryptor:
    """Wrapper around age CLI for file encryption (asymmetric key-pair based)."""

    def __init__(self, key_path: Path):
        self.key_path = key_path
        self.key_path.parent.mkdir(parents=True, exist_ok=True)
        self._public_key: Optional[str] = None

    def _get_public_key(self) -> str:
        """Get or generate age key pair and return public key."""
        if self._public_key:
            return self._public_key

        if not self.key_path.exists():
            # Generate new key pair
            subprocess.run(
                ["age-keygen", "-o", str(self.key_path)],
                check=True, capture_output=True
            )
            self.key_path.chmod(0o600)

        # Extract public key
        result = subprocess.run(
            ["age-keygen", "-y", str(self.key_path)],
            capture_output=True, text=True, check=True
        )
        self._public_key = result.stdout.strip()
        return self._public_key

    def encrypt_file(self, input_path: Path, output_path: Optional[Path] = None) -> Path:
        """Encrypt file with age using public key. Returns output path."""
        if output_path is None:
            output_path = input_path.with_suffix(input_path.suffix + ".age")

        public_key = self._get_public_key()

        subprocess.run(
            ["age", "-r", public_key, "-o", str(output_path), str(input_path)],
            check=True
        )

        input_path.unlink(missing_ok=True)
        return output_path

    def decrypt_file(self, input_path: Path, output_path: Optional[Path] = None) -> Path:
        """Decrypt file with age using private key. Returns output path."""
        if output_path is None:
            if input_path.suffix == ".age":
                output_path = input_path.with_suffix("")
            else:
                output_path = input_path.with_suffix(input_path.suffix + ".dec")

        subprocess.run(
            ["age", "--decrypt", "-i", str(self.key_path), "-o", str(output_path), str(input_path)],
            check=True
        )

        return output_path

    def decrypt_to_string(self, input_path: Path) -> str:
        """Decrypt file and return content as string."""
        with tempfile.NamedTemporaryFile(mode="w+", delete=False) as f:
            temp_path = Path(f.name)

        try:
            self.decrypt_file(input_path, temp_path)
            return temp_path.read_text(encoding="utf-8")
        finally:
            temp_path.unlink(missing_ok=True)


# Singleton instance
_age_encryptor: Optional[AgeEncryptor] = None


def get_age_encryptor() -> AgeEncryptor:
    global _age_encryptor
    if _age_encryptor is None:
        _age_encryptor = AgeEncryptor(Path(AGE_KEY_PATH))
    return _age_encryptor