"""Plain-language narration of already-computed facts with DeepSeek.

The model only rewrites numbers that pitchwx passes in. Every number in the
output must match an input number (or a unit conversion listed in the input);
otherwise, or on any API failure, a deterministic template is used instead.
Model name comes from DEEPSEEK_MODEL (default deepseek-flash); the key comes
from DEEPSEEK_API_KEY and is never sent to the browser.

Cost guard: DEEPSEEK_DAILY_CALL_LIMIT (default 200) caps calls per UTC day,
and identical inputs are cached for the day.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from .config import data_dir

logger = logging.getLogger(__name__)

SYSTEM_PROMPT_VERSION = "lidom-narrate-v2"
SYSTEM_PROMPT = (
    "You write short plain-language baseball weather notes from a JSON object of "
    "already-computed facts. Write 2 to 5 short sentences in English and the same "
    "in Spanish. Use only the facts given. Never add numbers, names or causes that "
    "are not in the input. Say 'about' for rounded numbers. Write numbers with a "
    "decimal point and no thousands separators in both languages. Do not mention "
    "betting odds, injuries or medical claims. Use plain baseball language. "
    'Return only JSON: {"en": "...", "es": "..."}'
)

DEFAULT_MODEL = "deepseek-flash"
DEFAULT_DAILY_CALL_LIMIT = 200
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
TEMPERATURE = 0.2
MAX_TOKENS = 400
TIMEOUT_S = 20
MAX_RETRIES = 2
RETRY_DELAY_S = 1.0

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_COMMA_DECIMAL_RE = re.compile(r"(?<=\d),(?=\d)")


@dataclass(frozen=True)
class Narration:
    """Bilingual narration and the path that produced it."""

    en: str
    es: str
    path: str

    def as_dict(self) -> dict[str, str]:
        return {"en": self.en, "es": self.es, "path": self.path}


def _decimals(token: str) -> int:
    token = token.lstrip("+-")
    if "." not in token:
        return 0
    return len(token.split(".", 1)[1])


def collect_input_numbers(facts: Any) -> list[tuple[float, int]]:
    """Every number in the facts (including numbers inside strings)."""
    found: list[tuple[float, int]] = []

    def walk(value: Any) -> None:
        if isinstance(value, bool) or value is None:
            return
        if isinstance(value, (int, float)):
            number = float(value)
            if math.isfinite(number):
                token = repr(value)
                found.append((number, _decimals(token)))
            return
        if isinstance(value, str):
            normalized = _COMMA_DECIMAL_RE.sub(".", value)
            for match in _NUMBER_RE.finditer(normalized):
                found.append((float(match.group()), _decimals(match.group())))
            return
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
            return
        if isinstance(value, (list, tuple)):
            for item in value:
                walk(item)

    walk(facts)
    if isinstance(facts, dict):
        for key in ("unit_conversions", "allowed_conversions"):
            if key in facts:
                walk(facts[key])
    return found


def _matches_input(token: str, input_numbers: list[tuple[float, int]]) -> bool:
    out_value = abs(float(token))
    out_decimals = _decimals(token)
    for value, in_decimals in input_numbers:
        abs_value = abs(value)
        if abs(round(abs_value, in_decimals) - round(out_value, in_decimals)) < 1e-9:
            return True
        if out_decimals < in_decimals and abs(abs_value - out_value) <= (
            0.5 * 10 ** (-out_decimals) + 1e-9
        ):
            return True
    return False


def ungrounded_numbers(text: str, facts: Any) -> list[str]:
    """Numbers in `text` that do not match a number in `facts`.

    Signs are ignored (a -1.5% density change may be written "1.5% thinner"),
    and a comma between digits is treated as a decimal point ("1,5%").
    """
    input_numbers = collect_input_numbers(facts)
    normalized = _COMMA_DECIMAL_RE.sub(".", text or "")
    return [
        match.group()
        for match in _NUMBER_RE.finditer(normalized)
        if not _matches_input(match.group(), input_numbers)
    ]


def check_grounding(text: str, facts: Any) -> bool:
    """True when every number in `text` matches a number in `facts`."""
    if not (text or "").strip():
        return False
    return not ungrounded_numbers(text, facts)


def _fmt_number(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def template_narration(facts: dict[str, Any]) -> dict[str, str]:
    """Deterministic bilingual fallback using only supplied facts."""
    park = facts.get("park") or facts.get("venue") or "LIDOM park"
    local_time = facts.get("local_time") or facts.get("game_time_local")
    temp_f = facts.get("temp_f")
    if temp_f is None:
        temp_f = facts.get("temperature_f")
    dair = facts.get("dair_pct")
    wind = facts.get("wind_description") or facts.get("wind")
    starters = facts.get("starters")

    en_parts = [f"Air report for {park}."]
    es_parts = [f"Informe de aire para {park}."]
    if local_time is not None:
        en_parts.append(f"Game time is {local_time}.")
        es_parts.append(f"Hora del juego: {local_time}.")
    if temp_f is not None:
        en_parts.append(f"Temperature is about {_fmt_number(temp_f)} F.")
        es_parts.append(f"La temperatura es de unos {_fmt_number(temp_f)} F.")
    if dair is not None:
        en_parts.append(f"Air density is about {_fmt_number(dair)}% versus the park norm.")
        es_parts.append(
            f"La densidad del aire es de unos {_fmt_number(dair)}% frente a lo normal."
        )
    if wind:
        if isinstance(wind, dict):
            wind_text = ", ".join(f"{k}: {_fmt_number(v)}" for k, v in wind.items())
        else:
            wind_text = str(wind)
        en_parts.append(f"Wind: {wind_text}.")
        es_parts.append(f"Viento: {wind_text}.")
    if starters:
        if isinstance(starters, dict):
            starter_text = ", ".join(f"{k}: {v}" for k, v in starters.items())
        elif isinstance(starters, (list, tuple)):
            starter_text = ", ".join(str(s) for s in starters)
        else:
            starter_text = str(starters)
        en_parts.append(f"Probable starters: {starter_text}.")
        es_parts.append(f"Abridores probables: {starter_text}.")
    return {"en": " ".join(en_parts), "es": " ".join(es_parts)}


def _parse_model_json(content: Any) -> dict[str, str] | None:
    if not isinstance(content, str):
        return None
    text = content.strip()
    if text.startswith("```"):
        lines = [line for line in text.splitlines() if not line.strip().startswith("```")]
        text = "\n".join(lines).strip()
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            payload = json.loads(text[start:end + 1])
        except (TypeError, ValueError):
            return None
    if not isinstance(payload, dict):
        return None
    en, es = payload.get("en"), payload.get("es")
    if not isinstance(en, str) or not isinstance(es, str):
        return None
    if not en.strip() or not es.strip():
        return None
    return {"en": en.strip(), "es": es.strip()}


def _cache_dir(cache_dir: Path | str | None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    return Path(data_dir()) / "cache" / "narrate"


def _cache_key(facts: Any) -> str:
    canonical = json.dumps(facts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _day_dir(cache_dir: Path, day: str) -> Path:
    return cache_dir / day


def _read_cache(cache_dir: Path, day: str, key: str) -> Narration | None:
    path = _day_dir(cache_dir, day) / f"{key}.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        en, es = payload["en"], payload["es"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(en, str) or not isinstance(es, str):
        return None
    return Narration(en=en, es=es, path="cache")


def _write_cache(cache_dir: Path, day: str, key: str, narration: Narration) -> None:
    try:
        folder = _day_dir(cache_dir, day)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{key}.json"
        path.write_text(
            json.dumps({"en": narration.en, "es": narration.es}, ensure_ascii=False),
            encoding="utf-8",
        )
    except OSError:
        logger.debug("narrate: could not write cache file")


def _daily_call_limit() -> int:
    raw = os.environ.get("DEEPSEEK_DAILY_CALL_LIMIT")
    if raw is None or raw == "":
        return DEFAULT_DAILY_CALL_LIMIT
    try:
        return max(0, int(raw))
    except ValueError:
        return DEFAULT_DAILY_CALL_LIMIT


def _reserve_api_call(cache_dir: Path, day: str) -> bool:
    """Count one API call for the day; False when the daily limit is reached."""
    folder = _day_dir(cache_dir, day)
    state_path = folder / f".calls-{day}.json"
    count = 0
    try:
        if state_path.exists():
            count = int(json.loads(state_path.read_text(encoding="utf-8")).get("count", 0))
    except (OSError, ValueError, TypeError, AttributeError):
        count = 0
    if count >= _daily_call_limit():
        return False
    try:
        folder.mkdir(parents=True, exist_ok=True)
        state_path.write_text(json.dumps({"count": count + 1}), encoding="utf-8")
    except OSError:
        logger.debug("narrate: could not persist daily call count")
    return True


def _make_client() -> Any | None:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI
    except ImportError:
        logger.warning("narrate: openai package not installed; install pitchwx[live]")
        return None
    return OpenAI(api_key=api_key, base_url=DEEPSEEK_BASE_URL)


def _model_name() -> str:
    return os.environ.get("DEEPSEEK_MODEL") or DEFAULT_MODEL


def _call_model(client: Any, facts: dict[str, Any], cache_dir: Path, day: str) -> Narration | None:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(facts, ensure_ascii=False, sort_keys=True)},
    ]
    model = _model_name()
    for attempt in range(MAX_RETRIES + 1):
        if not _reserve_api_call(cache_dir, day):
            logger.warning("narrate: daily DeepSeek call limit reached")
            return None
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=TEMPERATURE,
                max_tokens=MAX_TOKENS,
                timeout=TIMEOUT_S,
            )
            content = response.choices[0].message.content
        except Exception as exc:  # noqa: BLE001 - any API error falls back to template
            logger.warning("narrate: DeepSeek call failed (attempt %s): %s", attempt + 1, exc)
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY_S)
            continue
        parsed = _parse_model_json(content)
        if parsed is None:
            logger.warning("narrate: model output was not the expected JSON object")
            return None
        if not check_grounding(parsed["en"], facts) or not check_grounding(parsed["es"], facts):
            logger.warning("narrate: grounding check failed; using template")
            return None
        return Narration(en=parsed["en"], es=parsed["es"], path="deepseek")
    return None


def narrate(
    facts: dict[str, Any],
    use_api: bool = True,
    client: Any | None = None,
    cache_dir: Path | str | None = None,
    today: date | None = None,
) -> Narration:
    """Write English and Spanish narration from facts, with safe fallback.

    With use_api=False (for --dry-run or tests) or when no key/client is
    available, the deterministic template is returned.
    """
    day = (today or datetime.now(timezone.utc).date()).isoformat()
    folder = _cache_dir(cache_dir)
    key = _cache_key(facts)

    cached = _read_cache(folder, day, key)
    if cached is not None:
        logger.info("narrate: path=cache key=%s", key[:12])
        return cached

    narration: Narration | None = None
    if use_api:
        active_client = client if client is not None else _make_client()
        if active_client is None:
            logger.info("narrate: no DeepSeek client available; path=template")
        else:
            narration = _call_model(active_client, facts, folder, day)
    if narration is None:
        template = template_narration(facts)
        narration = Narration(en=template["en"], es=template["es"], path="template")
        logger.info("narrate: path=template key=%s", key[:12])
    else:
        logger.info("narrate: path=deepseek key=%s model=%s prompt=%s", key[:12],
                    _model_name(), SYSTEM_PROMPT_VERSION)
    _write_cache(folder, day, key, narration)
    return narration


def narration_text(narration: Narration) -> str:
    """Format narration for a notification message."""
    return f"EN: {narration.en}\nES: {narration.es}"
