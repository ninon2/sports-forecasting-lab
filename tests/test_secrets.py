from pathlib import Path

from core import config


def test_secret_file_defaults_to_user_config(monkeypatch):
    monkeypatch.delenv(config.SECRETS_ENV, raising=False)
    assert config.secret_file("x.key") == Path.home() / ".config" / "sports-ai-lab" / "x.key"


def test_secret_file_follows_environment(monkeypatch, tmp_path):
    monkeypatch.setenv(config.SECRETS_ENV, str(tmp_path))
    assert config.secret_file("x.key") == tmp_path / "x.key"


def test_no_key_file_is_tracked_in_the_repository():
    root = Path(config.ROOT)
    assert not [p for p in root.rglob("*.key") if ".git" not in p.parts]
