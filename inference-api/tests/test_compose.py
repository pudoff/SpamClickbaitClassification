"""Проверка конфигурации Compose без запуска контейнеров и доступа к рабочему .env."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

COMPOSE = Path(__file__).resolve().parents[2] / "compose.yaml"


@pytest.mark.skipif(not COMPOSE.is_file() or not shutil.which("docker"), reason="Нужны compose.yaml и Docker CLI")
def test_telegram_token_only_reaches_bot(tmp_path, monkeypatch):
    if subprocess.run(["docker", "compose", "version"], capture_output=True, timeout=15).returncode:
        pytest.skip("Не установлен Docker Compose")

    shutil.copyfile(COMPOSE, tmp_path / "compose.yaml")
    values = {"TELEGRAM_BOT_TOKEN": "test-token", "TAU": "0.37", "MODEL_META_PATH": "/models/custom.json"}
    for key in values:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.delenv("MODEL_FILE", raising=False)
    (tmp_path / ".env").write_text("".join(f"{key}={value}\n" for key, value in values.items()), encoding="utf-8")
    compose = ["docker", "compose", "-f", "compose.yaml", "--env-file", ".env"]
    config = subprocess.check_output(
        [*compose, "--profile", "*", "config", "--format", "json"],
        cwd=tmp_path,
        timeout=30,
    )
    services = json.loads(config)["services"]
    assert services["bot"]["environment"]["TELEGRAM_BOT_TOKEN"] == "test-token"
    for name in ("inference-api", "trainer"):
        assert "TELEGRAM_BOT_TOKEN" not in services[name].get("environment", {})
    api = services["inference-api"]["environment"]
    assert api["MODEL_PATH"] == "/models/ensemble_extended/manifest.json"
    assert api["TAU"] == values["TAU"]
    assert api["MODEL_META_PATH"] == values["MODEL_META_PATH"]
