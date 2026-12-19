"""Проверка локального FastAPI на комплектном OGG. Нужен только Python 3.9+."""

import argparse
import http.client
import json
import secrets
import sys
import time
from pathlib import Path

MODEL = "ensemble_extended@rubert-tiny2-fae211618e2d"
ASR = "gigaam-v3-e2e-rnnt@1"
AUDIO = Path(__file__).resolve().parent / "audio" / "demo.ogg"
CLASSES = {"normal": "Обычное сообщение", "spam": "Спам", "clickbait": "Кликбейт"}
HINTS = {
    "asr_unavailable": "Проверьте ASR_ENABLED=1 и загрузку моделей речи. Посмотрите журнал API.",
    "overloaded": "Распознавание занято. Повторите после завершения предыдущего запроса.",
    "unsupported_audio_format": "Проверьте формат записи и доступность FFmpeg в контейнере.",
    "audio_decode_failed": "Не удалось декодировать запись. Проверьте FFmpeg и файл demo.ogg.",
    "no_speech": "Детектор не нашёл речь.",
    "speech_too_short": "Речи в файле слишком мало.",
    "unsupported_language": "Детектор не подтвердил русский язык.",
}


def request(port, path, body=None, headers=None):
    # Прямое соединение с локальным API. Нет токенов, прокси и переходов по редиректам.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=150 if body else 10)
    try:
        conn.request("POST" if body else "GET", path, body=body, headers=headers or {})
        response = conn.getresponse()
        raw = response.read(1024 * 1024)
        print(f"{path}   HTTP {response.status}", flush=True)
        try:
            data = json.loads(raw)
        except (ValueError, UnicodeError) as exc:
            raise RuntimeError("Ответ не в формате JSON. Проверьте порт FastAPI.") from exc
        if not isinstance(data, dict):
            raise RuntimeError("Неожиданный формат ответа сервера.")
        if response.status != 200:
            reason = str(data.get("detail", ""))
            detail = HINTS.get(reason, "Проверьте версию сервиса и журнал inference-api.")
            raise RuntimeError(f"HTTP {response.status}. {detail}")
        return data
    finally:
        conn.close()


def multipart(audio):
    marker = "----VoiceDemo" + secrets.token_hex(16)
    prefix = (
        f'--{marker}\r\nContent-Disposition: form-data; name="source_kind"\r\n\r\nfile\r\n'
        f'--{marker}\r\nContent-Disposition: form-data; name="audio"; filename="demo.ogg"\r\n'
        'Content-Type: audio/ogg\r\n\r\n'
    ).encode("ascii")
    body = prefix + audio + f"\r\n--{marker}--\r\n".encode("ascii")
    return body, {"Content-Type": f"multipart/form-data; boundary={marker}"}


def check(port):
    if not AUDIO.is_file():
        raise RuntimeError("Отсутствует audio/demo.ogg рядом со скриптом.")
    health = request(port, "/healthcheck")
    if not health.get("model_loaded") or health.get("status") != "ok":
        raise RuntimeError("Классификатор ещё не готов.")
    info = request(port, "/model-info")
    print("Классификатор", info.get("model_version"))
    if info.get("model_version") != MODEL:
        raise RuntimeError("Ожидался " + MODEL + ". Проверьте MODEL_FILE и пересоберите сервис.")
    print("Отправляю demo.ogg в локальный API. Ожидаю распознавание…", flush=True)
    start = time.monotonic()
    answer = request(port, "/v1/classifications", *multipart(AUDIO.read_bytes()))
    elapsed = time.monotonic() - start
    models = answer.get("models") or {}
    print("Распознаватель", models.get("asr_model"))
    if models.get("asr_model") != ASR or models.get("classifier_model") != MODEL:
        raise RuntimeError("Версии аудиомодуля или классификатора отличаются от версии для защиты.")
    transcript = (answer.get("transcript") or "").strip()
    if not transcript:
        raise RuntimeError(HINTS.get(answer.get("reason"), "Пустая расшифровка. Проверьте аудиомодуль."))
    print("\nРасшифровка\n" + transcript)
    status, label, confidence = answer.get("status"), answer.get("label"), answer.get("confidence")
    if status == "uncertain":
        raise RuntimeError("Речь распознана. У модели недостаточно уверенности. Попробуйте другую фразу.")
    if status != "classified" or label not in CLASSES or not isinstance(confidence, (int, float)):
        raise RuntimeError("Нет ожидаемого ответа классификатора.")
    print(f"\n{CLASSES[label]} · уверенность {confidence:.1%} · время {elapsed:.1f} с")
    if label != "spam":
        print("Обратите внимание, для этой записи ожидался спам. Сверьте расшифровку.")
    print("Готово. Сервер обработал аудио. Теперь отправьте голосовое в чат с ботом.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000, help="Порт FastAPI на этом компьютере")
    port = parser.parse_args().port
    if not 1 <= port <= 65535:
        parser.error("Порт должен быть от 1 до 65535.")
    try:
        check(port)
    except (RuntimeError, OSError, http.client.HTTPException) as exc:
        print(f"\nПроверка не завершена. {exc}", file=sys.stderr)
        print("Проверьте порт и дождитесь запуска API. Журнал доступен по команде", file=sys.stderr)
        print("docker compose logs --tail 100 inference-api", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
