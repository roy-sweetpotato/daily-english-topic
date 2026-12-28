#!/usr/bin/env python3
"""Daily US Workplace Icebreaker generator for GitHub Actions + GitHub Pages.

Fetches trending US movies/TV shows via Gemini API (free-tier friendly, no search
grounding by default), avoids titles covered in the past 30 days (past_topics.md),
writes both daily_topics/YYYY-MM-DD_topic.md and daily_topics/YYYY-MM-DD_topic.html,
appends the topic to past_topics.md, and rebuilds index.html.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parent.parent
DAILY_DIR = REPO_ROOT / "daily_topics"
PAST_TOPICS_FILE = REPO_ROOT / "past_topics.md"
INDEX_FILE = REPO_ROOT / "index.html"
JST = ZoneInfo("Asia/Tokyo")

DEFAULT_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]

# Per-request HTTP timeout in milliseconds (45 seconds) so calls never hang.
REQUEST_TIMEOUT_MS = 45_000
# Number of full rounds across all candidate models, and wait between rounds.
MAX_ROUNDS = 2
ROUND_RETRY_DELAY_SECONDS = 15


def today_jst() -> datetime:
    return datetime.now(JST)


def load_recent_topics(days: int = 30) -> list[str]:
    """Return lines from past_topics.md within the last `days` days."""
    if not PAST_TOPICS_FILE.exists():
        return []
    cutoff = (today_jst() - timedelta(days=days)).date()
    recent: list[str] = []
    pattern = re.compile(r"^-\s*(\d{4}-\d{2}-\d{2})\s*:\s*(.+)$")
    for raw_line in PAST_TOPICS_FILE.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        match = pattern.match(line)
        if not match:
            continue
        try:
            entry_date = datetime.strptime(match.group(1), "%Y-%m-%d").date()
        except ValueError:
            continue
        if entry_date >= cutoff:
            recent.append(f"{match.group(1)}: {match.group(2).strip()}")
    return recent


def build_prompt(date_str: str, recent_topics: list[str]) -> str:
    if recent_topics:
        exclusion_block = "\n".join(f"- {item}" for item in recent_topics)
    else:
        exclusion_block = "（なし）"

    return f"""あなたは米国駐在・外資系ビジネスパーソン向けのトレンドリサーチャー兼英語コーチです。
本日は {date_str}（日本時間）です。

米国の主要ストリーミングサービス（Netflix / HBO Max / Apple TV+ / Prime Video / Disney+）や米国興行・エンタメ界で近年・直近に大きな話題となっている映画またはドラマを、アメリカの職場で雑談ネタとして盛り上がりやすい観点から**1本だけ**選定してください。

【過去30日間に扱った作品（これらとは重複させないこと）】
{exclusion_block}

選定した作品について、SNS反応・ミーム・議論ポイント、および邦題・日本での配信／公開状況も踏まえたうえで、以下のJSONスキーマに厳密に従って日本語（英語フレーズ部分のみ自然なアメリカ英語）で出力してください。
前置きや説明文は書かず、有効なJSONオブジェクトのみを返してください。

```json
{{
  "original_title": "原題（英語）",
  "japanese_title": "邦題（日本未公開・邦題未定なら空文字）",
  "platform_status": "配信媒体・公開状況（例: Netflix独占配信中（2026年12月23日配信開始））",
  "why_trending": "なぜ今アメリカで話題か（2文・2行程度で簡潔に）",
  "synopsis": "30秒あらすじ（背景と主人公・設定だけを簡潔に。ネタバレなし）",
  "talking_points": [
    {{
      "title": "盛り上がる話題ポイント1の見出し",
      "detail": "SNSでミーム化している演出、俳優の話題、議論が分かれている名場面など、相手が食いつきやすい具体ネタ（ネタバレ回避）"
    }},
    {{
      "title": "盛り上がる話題ポイント2の見出し",
      "detail": "同上"
    }}
  ],
  "phrases": {{
    "meeting_opener": {{
      "english": "会議冒頭で軽く振る一言（20秒で終わる自然なアメリカ英語）",
      "vocab": [
        {{"term": "英文中のイディオムや頻出しない単語", "meaning": "日本語での簡潔な意味・ニュアンス解説"}}
      ]
    }},
    "dinner_question": {{
      "english": "ディナーで話を広げる質問（相手に語ってもらう自然なアメリカ英語）",
      "vocab": [
        {{"term": "英文中のイディオムや頻出しない単語", "meaning": "日本語での簡潔な意味・ニュアンス解説"}}
      ]
    }},
    "reactions": [
      {{
        "label": "パターンA（使うシチュエーションを簡潔に）",
        "english": "相手が熱く語ってくれたときの自然な相槌（アメリカ英語）",
        "vocab": [
          {{"term": "英文中のイディオムや頻出しない単語", "meaning": "日本語での簡潔な意味・ニュアンス解説"}}
        ]
      }},
      {{
        "label": "パターンB（使うシチュエーションを簡潔に）",
        "english": "別の角度からの自然な相槌（アメリカ英語）",
        "vocab": [
          {{"term": "英文中のイディオムや頻出しない単語", "meaning": "日本語での簡潔な意味・ニュアンス解説"}}
        ]
      }}
    ]
  }}
}}
```

注意点:
- 各フレーズの `vocab` には、その英文に含まれるネイティブ特有のイディオム、口語表現、スラング、頻出しない単語など、日本の英語学習者が直感的に意味を取りにくい表現を3〜5個ピックアップして丁寧に解説してください。
- `vocab` の各要素は必ず `{{"term": "...", "meaning": "..."}}` のJSONオブジェクト形式にし、`["term", "meaning"]` のような配列形式にはしないでください。`talking_points` の各要素も必ず `{{"title": "...", "detail": "..."}}` のJSONオブジェクト形式にしてください。
- 存在しない作品や架空の配信日・キャストを捏造せず、確実に実在する作品と広く知られている話題・評価に基づいて書いてください。
"""


def _as_str(value: Any, joiner: str = " ") -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (list, tuple)):
        parts = [_as_str(v, joiner=joiner) for v in value]
        return joiner.join(p for p in parts if p).strip()
    if isinstance(value, dict):
        for key in ("text", "value", "english", "content", "detail", "title", "name"):
            if key in value and value[key]:
                return _as_str(value[key], joiner=joiner)
        return json.dumps(value, ensure_ascii=False)
    return str(value).strip()


def normalize_vocab(raw_vocab: Any) -> list[dict[str, str]]:
    """Normalize vocab into a list of {'term': str, 'meaning': str} dicts regardless of shape."""
    result: list[dict[str, str]] = []
    if not raw_vocab:
        return result

    if isinstance(raw_vocab, dict):
        # Either a single {'term': ..., 'meaning': ...} object or a {term: meaning} mapping.
        if any(k in raw_vocab for k in ("term", "word", "phrase", "idiom", "expression")):
            items: list[Any] = [raw_vocab]
        else:
            items = [{"term": k, "meaning": v} for k, v in raw_vocab.items()]
    elif isinstance(raw_vocab, (list, tuple)):
        items = list(raw_vocab)
    elif isinstance(raw_vocab, str):
        items = [line for line in raw_vocab.splitlines() if line.strip()]
    else:
        return result

    for entry in items:
        if isinstance(entry, dict):
            term = ""
            meaning = ""
            for k in ("term", "word", "phrase", "idiom", "expression", "key"):
                if entry.get(k):
                    term = _as_str(entry[k])
                    break
            for k in ("meaning", "explanation", "definition", "description", "japanese", "note", "value"):
                if entry.get(k):
                    meaning = _as_str(entry[k])
                    break
            if not term and not meaning and len(entry) == 1:
                only_k, only_v = next(iter(entry.items()))
                term = _as_str(only_k)
                meaning = _as_str(only_v)
            if term or meaning:
                result.append({"term": term or "表現", "meaning": meaning})
        elif isinstance(entry, (list, tuple)):
            # Handle nested list e.g. [["jump in", "本題に入る"]] or flat ["jump in", "本題に入る"].
            if len(entry) == 1 and isinstance(entry[0], (dict, list, tuple)):
                result.extend(normalize_vocab(entry[0]))
            elif len(entry) >= 2 and not isinstance(entry[0], (dict, list, tuple)):
                term = _as_str(entry[0])
                meaning = _as_str(entry[1:], joiner=" / ")
                if term or meaning:
                    result.append({"term": term or "表現", "meaning": meaning})
            elif len(entry) == 1:
                result.extend(normalize_vocab(_as_str(entry[0])))
            else:
                for sub in entry:
                    result.extend(normalize_vocab([sub]))
        elif isinstance(entry, str):
            text = entry.strip().lstrip("-•*・ ").strip()
            if not text:
                continue
            parts = re.split(r"\s*(?:：|:| - | — )\s*", text, maxsplit=1)
            if len(parts) == 2:
                result.append({"term": parts[0].strip("`\"' "), "meaning": parts[1].strip()})
            else:
                result.append({"term": text.strip("`\"' "), "meaning": ""})

    return result


def normalize_talking_points(raw_points: Any) -> list[dict[str, str]]:
    """Normalize talking_points into a list of {'title': str, 'detail': str} dicts."""
    if isinstance(raw_points, dict):
        items: list[Any] = [
            {"title": k, "detail": v} if not isinstance(v, dict) else {"title": v.get("title") or k, "detail": v.get("detail") or v.get("description") or ""}
            for k, v in raw_points.items()
        ]
    elif isinstance(raw_points, (list, tuple)):
        items = list(raw_points)
    elif isinstance(raw_points, str):
        items = [line for line in raw_points.splitlines() if line.strip()]
    else:
        items = []

    result: list[dict[str, str]] = []
    for idx, point in enumerate(items, start=1):
        if isinstance(point, dict):
            title = ""
            detail = ""
            for k in ("title", "heading", "topic", "point", "name"):
                if point.get(k):
                    title = _as_str(point[k])
                    break
            for k in ("detail", "description", "content", "body", "text", "explanation"):
                if point.get(k):
                    detail = _as_str(point[k])
                    break
            if title or detail:
                result.append({"title": title or f"話題ポイント{idx}", "detail": detail})
        elif isinstance(point, (list, tuple)):
            if len(point) >= 2:
                result.append({"title": _as_str(point[0]) or f"話題ポイント{idx}", "detail": _as_str(point[1:], joiner=" ")})
            elif len(point) == 1:
                result.append({"title": f"話題ポイント{idx}", "detail": _as_str(point[0])})
        elif isinstance(point, str):
            text = point.strip().lstrip("1234567890.-•*・ ").strip()
            parts = re.split(r"\s*(?:：|:)\s*", text, maxsplit=1)
            if len(parts) == 2:
                result.append({"title": parts[0].strip(), "detail": parts[1].strip()})
            elif text:
                result.append({"title": f"話題ポイント{idx}", "detail": text})
    return result


def normalize_phrase_item(raw_item: Any, default_label: str = "") -> dict[str, Any]:
    """Normalize a phrase item into {'label': str, 'english': str, 'vocab': list[dict]}."""
    label = default_label
    english = ""
    vocab: list[dict[str, str]] = []

    if isinstance(raw_item, dict):
        if raw_item.get("label"):
            label = _as_str(raw_item["label"])
        for k in ("english", "phrase", "sentence", "text", "quote"):
            if raw_item.get(k):
                english = _as_str(raw_item[k])
                break
        for k in ("vocab", "vocabulary", "notes", "explanations", "idioms", "words"):
            if k in raw_item and raw_item[k] is not None:
                vocab = normalize_vocab(raw_item[k])
                break
    elif isinstance(raw_item, (list, tuple)):
        if len(raw_item) == 1 and isinstance(raw_item[0], dict):
            return normalize_phrase_item(raw_item[0], default_label=default_label)
        if len(raw_item) >= 3 and isinstance(raw_item[0], str) and isinstance(raw_item[1], str):
            label = _as_str(raw_item[0]) or default_label
            english = _as_str(raw_item[1])
            vocab = normalize_vocab(raw_item[2])
        elif len(raw_item) >= 2:
            english = _as_str(raw_item[0])
            vocab = normalize_vocab(raw_item[1])
        elif len(raw_item) == 1:
            english = _as_str(raw_item[0])
    elif isinstance(raw_item, str):
        english = raw_item.strip()

    item: dict[str, Any] = {"english": english, "vocab": vocab}
    if label:
        item["label"] = label
    return item


def normalize_topic_data(raw: Any) -> dict[str, Any]:
    """Normalize model JSON output into the strict dict structure expected by renderers."""
    if isinstance(raw, list) and raw and isinstance(raw[0], dict):
        raw = raw[0]
    if not isinstance(raw, dict):
        raise ValueError(f"Expected top-level JSON object, got {type(raw).__name__}")

    phrases_raw = raw.get("phrases")
    if not isinstance(phrases_raw, dict):
        raise ValueError("Missing or invalid 'phrases' object.")

    reactions_raw = phrases_raw.get("reactions")
    reactions_list: list[dict[str, Any]] = []
    if isinstance(reactions_raw, dict):
        for idx, (k, v) in enumerate(reactions_raw.items(), start=1):
            reactions_list.append(
                normalize_phrase_item(v, default_label=_as_str(k) or f"パターン{idx}")
            )
    elif isinstance(reactions_raw, (list, tuple)):
        for idx, item in enumerate(reactions_raw, start=1):
            default_lbl = f"パターン{'A' if idx == 1 else 'B' if idx == 2 else idx}"
            reactions_list.append(normalize_phrase_item(item, default_label=default_lbl))
    elif isinstance(reactions_raw, str) and reactions_raw.strip():
        reactions_list.append(normalize_phrase_item(reactions_raw, default_label="パターンA"))

    normalized: dict[str, Any] = {
        "original_title": _as_str(raw.get("original_title")),
        "japanese_title": _as_str(raw.get("japanese_title")),
        "platform_status": _as_str(raw.get("platform_status")),
        "why_trending": _as_str(raw.get("why_trending"), joiner="\n"),
        "synopsis": _as_str(raw.get("synopsis"), joiner="\n"),
        "talking_points": normalize_talking_points(raw.get("talking_points")),
        "phrases": {
            "meeting_opener": normalize_phrase_item(phrases_raw.get("meeting_opener")),
            "dinner_question": normalize_phrase_item(phrases_raw.get("dinner_question")),
            "reactions": reactions_list,
        },
    }
    return normalized


def extract_json(raw_text: str) -> dict[str, Any]:
    """Extract, normalize, and validate a JSON object from model text output."""
    text = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fenced:
        candidate = fenced.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("No JSON object found in model output.")
        candidate = text[start : end + 1]
    raw_data = json.loads(candidate)
    data = normalize_topic_data(raw_data)
    validate_topic_data(data)
    return data


def validate_topic_data(data: dict[str, Any]) -> None:
    required_str = [
        "original_title",
        "platform_status",
        "why_trending",
        "synopsis",
    ]
    for key in required_str:
        if not data.get(key):
            raise ValueError(f"Missing or empty required field: {key}")
    if not data.get("talking_points"):
        raise ValueError("Missing talking_points.")
    phrases = data["phrases"]
    if not phrases["meeting_opener"].get("english"):
        raise ValueError("Missing phrases.meeting_opener.english")
    if not phrases["dinner_question"].get("english"):
        raise ValueError("Missing phrases.dinner_question.english")
    if not phrases["reactions"] or not phrases["reactions"][0].get("english"):
        raise ValueError("Missing phrases.reactions")


def is_transient_error(exc: Exception) -> bool:
    """Return True for transient errors (429, 503, 500, 504, timeouts) worth failing over / retrying."""
    code = getattr(exc, "code", None)
    if code in {408, 429, 500, 502, 503, 504}:
        return True
    msg = str(exc).upper()
    return any(
        token in msg
        for token in (
            "429",
            "RESOURCE_EXHAUSTED",
            "503",
            "UNAVAILABLE",
            "504",
            "DEADLINE_EXCEEDED",
            "TIMEOUT",
            "TIMED OUT",
        )
    )


def create_gemini_client(api_key: str) -> Any:
    """Create a Gemini client with strict per-request timeout and no hidden SDK retry hangs."""
    from google import genai
    from google.genai import types

    http_kwargs: dict[str, Any] = {"timeout": REQUEST_TIMEOUT_MS}
    if hasattr(types, "HttpRetryOptions"):
        # Disable hidden multi-minute SDK retries so 429/503 immediately fails over to the next model.
        http_kwargs["retry_options"] = types.HttpRetryOptions(attempts=1)

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(**http_kwargs),
    )


def generate_across_models(
    client: Any,
    models_to_try: list[str],
    contents: str,
    config: Any,
    label: str,
) -> tuple[str, str]:
    """Try each model in order; on 429/503/timeout immediately fail over to the next model."""
    last_error: Exception | None = None

    for round_idx in range(1, MAX_ROUNDS + 1):
        round_had_transient = False
        for model_name in models_to_try:
            started = time.monotonic()
            try:
                print(
                    f"[info] Calling {model_name} ({label}, round {round_idx}/{MAX_ROUNDS}, "
                    f"timeout={REQUEST_TIMEOUT_MS // 1000}s)",
                    flush=True,
                )
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=config,
                )
                elapsed = time.monotonic() - started
                if response.text:
                    print(
                        f"[info] Succeeded with {model_name} ({label}) in {elapsed:.1f}s",
                        flush=True,
                    )
                    return response.text, model_name
                raise RuntimeError(f"Empty response from {model_name} ({label})")
            except Exception as exc:  # noqa: BLE001
                elapsed = time.monotonic() - started
                last_error = exc
                if is_transient_error(exc):
                    round_had_transient = True
                    print(
                        f"[warn] Transient error on {model_name} after {elapsed:.1f}s "
                        f"(switching immediately to next model): {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
                else:
                    print(
                        f"[warn] Model {model_name} failed after {elapsed:.1f}s: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )

        if round_idx < MAX_ROUNDS and round_had_transient:
            print(
                f"[info] All models hit transient errors in round {round_idx}; "
                f"waiting {ROUND_RETRY_DELAY_SECONDS}s before round {round_idx + 1}...",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(ROUND_RETRY_DELAY_SECONDS)
        elif round_idx < MAX_ROUNDS:
            break

    raise RuntimeError(f"All Gemini models failed ({label}). Last error: {last_error}")


def build_response_schema(types: Any) -> Any:
    """Build a strict Gemini response_schema so arrays/objects match our exact contract."""
    vocab_item = types.Schema(
        type=types.Type.OBJECT,
        properties={
            "term": types.Schema(type=types.Type.STRING),
            "meaning": types.Schema(type=types.Type.STRING),
        },
        required=["term", "meaning"],
    )
    phrase_obj = types.Schema(
        type=types.Type.OBJECT,
        properties={
            "english": types.Schema(type=types.Type.STRING),
            "vocab": types.Schema(type=types.Type.ARRAY, items=vocab_item),
        },
        required=["english", "vocab"],
    )
    reaction_obj = types.Schema(
        type=types.Type.OBJECT,
        properties={
            "label": types.Schema(type=types.Type.STRING),
            "english": types.Schema(type=types.Type.STRING),
            "vocab": types.Schema(type=types.Type.ARRAY, items=vocab_item),
        },
        required=["label", "english", "vocab"],
    )
    point_obj = types.Schema(
        type=types.Type.OBJECT,
        properties={
            "title": types.Schema(type=types.Type.STRING),
            "detail": types.Schema(type=types.Type.STRING),
        },
        required=["title", "detail"],
    )
    return types.Schema(
        type=types.Type.OBJECT,
        properties={
            "original_title": types.Schema(type=types.Type.STRING),
            "japanese_title": types.Schema(type=types.Type.STRING),
            "platform_status": types.Schema(type=types.Type.STRING),
            "why_trending": types.Schema(type=types.Type.STRING),
            "synopsis": types.Schema(type=types.Type.STRING),
            "talking_points": types.Schema(type=types.Type.ARRAY, items=point_obj),
            "phrases": types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "meeting_opener": phrase_obj,
                    "dinner_question": phrase_obj,
                    "reactions": types.Schema(type=types.Type.ARRAY, items=reaction_obj),
                },
                required=["meeting_opener", "dinner_question", "reactions"],
            ),
        },
        required=[
            "original_title",
            "japanese_title",
            "platform_status",
            "why_trending",
            "synopsis",
            "talking_points",
            "phrases",
        ],
    )


def call_gemini(date_str: str, recent_topics: list[str]) -> dict[str, Any]:
    from google.genai import types

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Add it to GitHub Repository Secrets (Settings -> Secrets and variables -> Actions)."
        )

    client = create_gemini_client(api_key)

    env_model = os.environ.get("GEMINI_MODEL", "").strip()
    candidate_models = [env_model] + DEFAULT_MODELS if env_model else list(DEFAULT_MODELS)
    seen: set[str] = set()
    models_to_try = [m for m in candidate_models if m and not (m in seen or seen.add(m))]

    # Always run with google_search=OFF on the free tier to avoid grounding 429s.
    prompt = build_prompt(date_str, recent_topics)
    schema = build_response_schema(types)
    gen_config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=schema,
        temperature=0.4,
    )

    raw_text, used_model = generate_across_models(
        client=client,
        models_to_try=models_to_try,
        contents=prompt,
        config=gen_config,
        label="google_search=OFF",
    )

    try:
        return extract_json(raw_text)
    except Exception as parse_err:  # noqa: BLE001
        print(
            f"[warn] Initial JSON parse failed ({parse_err}); attempting repair...",
            file=sys.stderr,
            flush=True,
        )
        repair_prompt = (
            "以下のテキストを、内容を変えずに有効な単一のJSONオブジェクトのみへ整形してください。"
            "余計な解説は出力せず、JSONだけを返してください。\n\n"
            f"{raw_text}"
        )
        repair_models = [used_model] + [m for m in models_to_try if m != used_model]
        repair_text, _ = generate_across_models(
            client=client,
            models_to_try=repair_models,
            contents=repair_prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=schema,
                temperature=0.0,
            ),
            label="json_repair",
        )
        return extract_json(repair_text)


def format_title_pair(original: str, japanese: str) -> str:
    jp = (japanese or "").strip()
    if jp:
        return f"*{original}*（邦題：『{jp}』）"
    return f"*{original}*"


def render_markdown(date_str: str, data: dict[str, Any]) -> str:
    original = data["original_title"].strip()
    japanese = (data.get("japanese_title") or "").strip()
    title_line = format_title_pair(original, japanese)

    lines: list[str] = [
        f"# {date_str} US Workplace Icebreaker",
        "",
        "## 今日の1本",
        f"- **作品名**：{title_line}",
        f"- **配信媒体・公開状況**：{data['platform_status'].strip()}",
        "- **なぜ今アメリカで話題か**：",
        f"  {data['why_trending'].strip()}",
        "",
        "## 30秒あらすじ",
        data["synopsis"].strip(),
        "",
        "## 盛り上がる特徴的なシーン・話題ポイント（2点）",
    ]

    for idx, point in enumerate(data["talking_points"][:2], start=1):
        lines.append(f"{idx}. **{point['title'].strip()}**")
        lines.append(f"   {point['detail'].strip()}")

    phrases = data["phrases"]
    lines.extend(["", "## そのまま使える英語Ice Breakフレーズ", ""])

    def append_phrase(heading: str, item: Any, heading_level: str = "###") -> None:
        normalized_item = normalize_phrase_item(item)
        lines.append(f"{heading_level} {heading}")
        lines.append(f"> \"{normalized_item['english'].strip().strip('\"')}\"")
        lines.append("")
        vocab = normalize_vocab(normalized_item.get("vocab"))
        if vocab:
            lines.append("**語句・イディオム解説**")
            for entry in vocab:
                term = entry["term"].strip()
                meaning = entry["meaning"].strip()
                if meaning:
                    lines.append(f"- **`{term}`**：{meaning}")
                else:
                    lines.append(f"- **`{term}`**")
            lines.append("")

    append_phrase("1. 会議冒頭で軽く振る一言（20秒で終わる表現）", phrases["meeting_opener"])
    append_phrase("2. ディナーで話を広げる質問（相手に語ってもらう表現）", phrases["dinner_question"])

    lines.append("### 3. 相手が熱く語ってくれたときの自然な相槌（2パターン）")
    lines.append("")
    for reaction in phrases["reactions"][:2]:
        label = reaction.get("label", "パターン").strip()
        append_phrase(label, reaction, heading_level="####")

    return "\n".join(lines).rstrip() + "\n"


def render_vocab_html(vocab: Any) -> str:
    entries = normalize_vocab(vocab)
    if not entries:
        return ""
    items = []
    for entry in entries:
        term = html.escape(entry["term"].strip())
        meaning = html.escape(entry["meaning"].strip())
        if meaning:
            items.append(f'            <li><code class="term">{term}</code>：{meaning}</li>')
        else:
            items.append(f'            <li><code class="term">{term}</code></li>')
    items_html = "\n".join(items)
    return (
        '        <div class="vocab-box">\n'
        '          <p class="vocab-title">語句・イディオム解説</p>\n'
        '          <ul class="vocab-list">\n'
        f"{items_html}\n"
        "          </ul>\n"
        "        </div>"
    )


def render_topic_html(date_str: str, data: dict[str, Any]) -> str:
    original = data["original_title"].strip()
    japanese = (data.get("japanese_title") or "").strip()
    platform_status = data["platform_status"].strip()
    why_trending = data["why_trending"].strip()
    synopsis = data["synopsis"].strip()

    esc_orig = html.escape(original)
    esc_jp = html.escape(japanese)
    esc_platform = html.escape(platform_status)
    esc_why = html.escape(why_trending).replace("\n", "<br />")
    esc_synopsis = html.escape(synopsis).replace("\n", "<br />")

    subtitle_parts = []
    if esc_jp:
        subtitle_parts.append(f"邦題：『{esc_jp}』")
    subtitle_parts.append(esc_platform)
    subtitle_html = " ／ ".join(subtitle_parts)

    title_pair_html = (
        f"<em>{esc_orig}</em>（『{esc_jp}』）" if esc_jp else f"<em>{esc_orig}</em>"
    )

    points_html_list = []
    for point in data["talking_points"][:2]:
        p_title = html.escape(point["title"].strip())
        p_detail = html.escape(point["detail"].strip())
        points_html_list.append(
            "        <li>\n"
            f'          <span class="point-title">{p_title}</span>\n'
            f"          {p_detail}\n"
            "        </li>"
        )
    points_html = "\n".join(points_html_list)

    phrases = data["phrases"]
    opener_en = html.escape(phrases["meeting_opener"]["english"].strip().strip('"'))
    opener_vocab = render_vocab_html(phrases["meeting_opener"].get("vocab") or [])

    dinner_en = html.escape(phrases["dinner_question"]["english"].strip().strip('"'))
    dinner_vocab = render_vocab_html(phrases["dinner_question"].get("vocab") or [])

    reactions_blocks = []
    for reaction in phrases["reactions"][:2]:
        r_label = html.escape(reaction.get("label", "パターン").strip())
        r_en = html.escape(reaction["english"].strip().strip('"'))
        r_vocab = render_vocab_html(reaction.get("vocab") or [])
        reactions_blocks.append(
            f"        <h4>{r_label}</h4>\n"
            '        <blockquote class="en-phrase">\n'
            f'          "{r_en}"\n'
            "        </blockquote>\n"
            f"{r_vocab}"
        )
    reactions_html = "\n\n".join(reactions_blocks)

    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta name="theme-color" content="#1f2937" />
  <title>{date_str} US Workplace Icebreaker — {esc_orig}</title>
  <style>
    :root {{
      --bg: #f6f4ef;
      --card: #ffffff;
      --text: #1f2428;
      --muted: #586069;
      --accent: #b45309;
      --accent-soft: #fef3c7;
      --border: #e5e0d5;
      --quote-bg: #faf8f4;
      --vocab-bg: #f8fafc;
      --vocab-border: #dbe3ec;
      --code-bg: #eef2f6;
      --code-text: #0f3d6e;
    }}

    * {{ box-sizing: border-box; }}

    body {{
      margin: 0;
      padding: 1.5rem 1rem 4rem;
      background-color: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Hiragino Sans", "Hiragino Kaku Gothic ProN", "Yu Gothic UI", "Meiryo", sans-serif;
      line-height: 1.75;
    }}

    .container {{
      max-width: 820px;
      margin: 0 auto;
    }}

    .top-nav {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 1rem;
      font-size: 0.9rem;
    }}

    .top-nav a {{
      color: var(--accent);
      text-decoration: none;
      font-weight: 600;
    }}

    .top-nav a:hover {{
      text-decoration: underline;
    }}

    header.hero {{
      background: linear-gradient(135deg, #1f2937 0%, #374151 100%);
      color: #f9fafb;
      padding: 1.85rem 1.85rem 1.65rem;
      border-radius: 16px;
      margin-bottom: 1.4rem;
      box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
    }}

    .badge {{
      display: inline-block;
      background: rgba(251, 191, 36, 0.18);
      color: #fde68a;
      border: 1px solid rgba(251, 191, 36, 0.35);
      font-size: 0.78rem;
      font-weight: 600;
      letter-spacing: 0.04em;
      padding: 0.2rem 0.65rem;
      border-radius: 999px;
      margin-bottom: 0.75rem;
    }}

    header.hero h1 {{
      margin: 0 0 0.35rem;
      font-size: 1.6rem;
      line-height: 1.3;
    }}

    header.hero .subtitle {{
      margin: 0;
      color: #d1d5db;
      font-size: 0.94rem;
    }}

    section.card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1.45rem 1.65rem;
      margin-bottom: 1.2rem;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }}

    h2 {{
      margin: 0 0 1rem;
      font-size: 1.18rem;
      color: var(--text);
      display: flex;
      align-items: center;
      gap: 0.5rem;
      border-bottom: 2px solid var(--accent-soft);
      padding-bottom: 0.45rem;
    }}

    h2 .tag {{
      display: inline-block;
      width: 6px;
      height: 1.15em;
      background: var(--accent);
      border-radius: 3px;
    }}

    h3 {{
      margin: 1.35rem 0 0.6rem;
      font-size: 1.02rem;
      color: #111827;
    }}

    h4 {{
      margin: 1.05rem 0 0.45rem;
      font-size: 0.95rem;
      color: #374151;
    }}

    .meta-grid {{
      display: grid;
      grid-template-columns: 150px 1fr;
      gap: 0.55rem 1rem;
      margin: 0;
    }}

    .meta-grid dt {{
      font-weight: 700;
      color: var(--muted);
      font-size: 0.92rem;
    }}

    .meta-grid dd {{
      margin: 0;
      font-size: 0.97rem;
    }}

    p {{ margin: 0.5rem 0; }}

    ol.points {{
      margin: 0;
      padding-left: 1.35rem;
    }}

    ol.points li {{ margin-bottom: 1rem; }}
    ol.points li:last-child {{ margin-bottom: 0; }}

    .point-title {{
      display: block;
      font-weight: 700;
      color: #111827;
      margin-bottom: 0.25rem;
    }}

    .phrase-block {{ margin-bottom: 1.5rem; }}
    .phrase-block:last-child {{ margin-bottom: 0; }}

    blockquote.en-phrase {{
      margin: 0.5rem 0 0.75rem;
      padding: 1rem 1.2rem;
      background: var(--quote-bg);
      border-left: 4px solid var(--accent);
      border-radius: 0 10px 10px 0;
      font-family: Georgia, "Times New Roman", serif;
      font-size: 1.05rem;
      line-height: 1.65;
      color: #111827;
    }}

    .vocab-box {{
      background: var(--vocab-bg);
      border: 1px solid var(--vocab-border);
      border-radius: 10px;
      padding: 0.85rem 1.1rem;
    }}

    .vocab-title {{
      font-size: 0.84rem;
      font-weight: 700;
      color: var(--muted);
      letter-spacing: 0.03em;
      margin: 0 0 0.45rem;
    }}

    .vocab-list {{
      margin: 0;
      padding-left: 1.15rem;
      font-size: 0.93rem;
    }}

    .vocab-list li {{ margin-bottom: 0.35rem; }}
    .vocab-list li:last-child {{ margin-bottom: 0; }}

    code.term {{
      background: var(--code-bg);
      color: var(--code-text);
      font-family: Consolas, "SFMono-Regular", Menlo, monospace;
      font-size: 0.88em;
      font-weight: 700;
      padding: 0.12rem 0.4rem;
      border-radius: 5px;
      margin-right: 0.2rem;
    }}

    footer {{
      text-align: center;
      color: var(--muted);
      font-size: 0.82rem;
      margin-top: 1.75rem;
    }}

    footer a {{
      color: var(--accent);
      text-decoration: none;
    }}

    @media (max-width: 600px) {{
      body {{ padding: 1rem 0.75rem 2.5rem; }}
      header.hero, section.card {{ padding: 1.2rem; }}
      header.hero h1 {{ font-size: 1.38rem; }}
      .meta-grid {{ grid-template-columns: 1fr; gap: 0.2rem; }}
      .meta-grid dt {{ margin-top: 0.6rem; }}
    }}
  </style>
</head>
<body>
  <div class="container">
    <nav class="top-nav">
      <a href="../index.html">← 一覧に戻る</a>
      <a href="{date_str}_topic.md">Markdown版</a>
    </nav>

    <header class="hero">
      <div class="badge">US WORKPLACE ICEBREAKER · {date_str}</div>
      <h1><em>{esc_orig}</em></h1>
      <p class="subtitle">{subtitle_html}</p>
    </header>

    <section class="card">
      <h2><span class="tag"></span>今日の1本</h2>
      <dl class="meta-grid">
        <dt>原題（邦題）</dt>
        <dd>{title_pair_html}</dd>
        <dt>配信媒体・公開状況</dt>
        <dd>{esc_platform}</dd>
        <dt>なぜ今アメリカで話題か</dt>
        <dd>{esc_why}</dd>
      </dl>
    </section>

    <section class="card">
      <h2><span class="tag"></span>30秒あらすじ（ネタバレなし）</h2>
      <p>{esc_synopsis}</p>
    </section>

    <section class="card">
      <h2><span class="tag"></span>盛り上がる特徴的なシーン・話題ポイント（2点）</h2>
      <ol class="points">
{points_html}
      </ol>
    </section>

    <section class="card">
      <h2><span class="tag"></span>そのまま使える英語Ice Breakフレーズ</h2>

      <div class="phrase-block">
        <h3>1. 会議冒頭で軽く振る一言（20秒で終わる表現）</h3>
        <blockquote class="en-phrase">
          "{opener_en}"
        </blockquote>
{opener_vocab}
      </div>

      <div class="phrase-block">
        <h3>2. ディナーで話を広げる質問（相手に語ってもらう表現）</h3>
        <blockquote class="en-phrase">
          "{dinner_en}"
        </blockquote>
{dinner_vocab}
      </div>

      <div class="phrase-block">
        <h3>3. 相手が熱く語ってくれたときの自然な相槌（2パターン）</h3>

{reactions_html}
      </div>
    </section>

    <footer>
      Daily US Icebreaker · Generated on {date_str} (Asia/Tokyo) · <a href="../index.html">アーカイブ一覧</a>
    </footer>
  </div>
</body>
</html>
"""


def update_past_topics(date_str: str, original: str, japanese: str) -> None:
    entry_title = f"{original}（{japanese}）" if japanese else original
    new_line = f"- {date_str}: {entry_title}"

    if not PAST_TOPICS_FILE.exists():
        PAST_TOPICS_FILE.write_text(f"# Past Topics\n\n{new_line}\n", encoding="utf-8")
        return

    lines = PAST_TOPICS_FILE.read_text(encoding="utf-8").splitlines()
    date_prefix = f"- {date_str}:"
    updated = False
    for idx, line in enumerate(lines):
        if line.strip().startswith(date_prefix):
            lines[idx] = new_line
            updated = True
            break

    if not updated:
        if lines and lines[-1].strip() != "":
            lines.append(new_line)
        else:
            lines.append(new_line)

    PAST_TOPICS_FILE.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def parse_topic_metadata(html_path: Path, past_map: dict[str, str]) -> dict[str, str]:
    date_match = re.match(r"^(\d{4}-\d{2}-\d{2})_topic\.html$", html_path.name)
    date_str = date_match.group(1) if date_match else html_path.stem
    content = html_path.read_text(encoding="utf-8", errors="ignore")

    h1_match = re.search(r"<h1[^>]*>(.*?)</h1>", content, flags=re.DOTALL | re.IGNORECASE)
    sub_match = re.search(
        r'<p class="subtitle"[^>]*>(.*?)</p>', content, flags=re.DOTALL | re.IGNORECASE
    )

    def strip_tags(raw: str) -> str:
        return html.unescape(re.sub(r"<[^>]+>", "", raw)).strip()

    title = strip_tags(h1_match.group(1)) if h1_match else past_map.get(date_str, date_str)
    subtitle = strip_tags(sub_match.group(1)) if sub_match else past_map.get(date_str, "")

    return {
        "date": date_str,
        "title": title,
        "subtitle": subtitle,
        "href": f"daily_topics/{html_path.name}",
    }


def rebuild_index() -> None:
    DAILY_DIR.mkdir(parents=True, exist_ok=True)

    past_map: dict[str, str] = {}
    if PAST_TOPICS_FILE.exists():
        pattern = re.compile(r"^-\s*(\d{4}-\d{2}-\d{2})\s*:\s*(.+)$")
        for raw_line in PAST_TOPICS_FILE.read_text(encoding="utf-8").splitlines():
            m = pattern.match(raw_line.strip())
            if m:
                past_map[m.group(1)] = m.group(2).strip()

    html_files = sorted(DAILY_DIR.glob("*_topic.html"), reverse=True)
    entries = [parse_topic_metadata(p, past_map) for p in html_files]

    if entries:
        latest = entries[0]
        latest_card = f"""    <section class="latest-card">
      <div class="latest-badge">LATEST · {html.escape(latest['date'])}</div>
      <h2>{html.escape(latest['title'])}</h2>
      <p class="latest-sub">{html.escape(latest['subtitle'])}</p>
      <a class="cta-btn" href="{html.escape(latest['href'])}">今日のトピックを読む →</a>
    </section>"""
    else:
        latest_card = """    <section class="latest-card">
      <div class="latest-badge">READY</div>
      <h2>まだ記事がありません</h2>
      <p class="latest-sub">毎朝7:00（日本時間）に自動で更新されます。</p>
    </section>"""

    archive_items = []
    for item in entries:
        archive_items.append(
            "        <li>\n"
            f'          <a href="{html.escape(item["href"])}">\n'
            f'            <span class="date">{html.escape(item["date"])}</span>\n'
            f'            <span class="item-title">{html.escape(item["title"])}</span>\n'
            f'            <span class="item-sub">{html.escape(item["subtitle"])}</span>\n'
            "          </a>\n"
            "        </li>"
        )
    archive_html = "\n".join(archive_items) if archive_items else "        <li class=\"empty\">履歴はまだありません。</li>"

    updated_label = today_jst().strftime("%Y-%m-%d %H:%M JST")

    index_html = f"""<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta name="theme-color" content="#1f2937" />
  <meta name="apple-mobile-web-app-capable" content="yes" />
  <meta name="apple-mobile-web-app-title" content="US Icebreaker" />
  <title>Daily US Workplace Icebreaker</title>
  <style>
    :root {{
      --bg: #f6f4ef;
      --card: #ffffff;
      --text: #1f2428;
      --muted: #586069;
      --accent: #b45309;
      --border: #e5e0d5;
    }}

    * {{ box-sizing: border-box; }}

    body {{
      margin: 0;
      padding: 1.5rem 1rem 3.5rem;
      background-color: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Hiragino Sans", "Hiragino Kaku Gothic ProN", "Yu Gothic UI", "Meiryo", sans-serif;
      line-height: 1.65;
    }}

    .container {{
      max-width: 760px;
      margin: 0 auto;
    }}

    header {{
      margin-bottom: 1.25rem;
    }}

    header h1 {{
      margin: 0 0 0.25rem;
      font-size: 1.5rem;
      letter-spacing: -0.01em;
    }}

    header p {{
      margin: 0;
      color: var(--muted);
      font-size: 0.92rem;
    }}

    .latest-card {{
      background: linear-gradient(135deg, #1f2937 0%, #374151 100%);
      color: #f9fafb;
      padding: 1.75rem;
      border-radius: 16px;
      margin-bottom: 1.5rem;
      box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
    }}

    .latest-badge {{
      display: inline-block;
      background: rgba(251, 191, 36, 0.2);
      color: #fde68a;
      border: 1px solid rgba(251, 191, 36, 0.4);
      font-size: 0.76rem;
      font-weight: 700;
      letter-spacing: 0.05em;
      padding: 0.2rem 0.65rem;
      border-radius: 999px;
      margin-bottom: 0.75rem;
    }}

    .latest-card h2 {{
      margin: 0 0 0.35rem;
      font-size: 1.5rem;
      line-height: 1.3;
    }}

    .latest-sub {{
      margin: 0 0 1.2rem;
      color: #d1d5db;
      font-size: 0.93rem;
    }}

    .cta-btn {{
      display: inline-block;
      background: #f59e0b;
      color: #111827;
      font-weight: 700;
      text-decoration: none;
      padding: 0.7rem 1.25rem;
      border-radius: 10px;
      font-size: 0.95rem;
      transition: background 0.15s ease;
    }}

    .cta-btn:hover {{
      background: #fbbf24;
    }}

    .archive-section {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 1.25rem 1.4rem;
      box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }}

    .archive-section h3 {{
      margin: 0 0 0.9rem;
      font-size: 1.05rem;
      color: var(--text);
    }}

    ul.archive-list {{
      list-style: none;
      margin: 0;
      padding: 0;
    }}

    ul.archive-list li {{
      border-top: 1px solid var(--border);
    }}

    ul.archive-list li:first-child {{
      border-top: none;
    }}

    ul.archive-list a {{
      display: block;
      padding: 0.85rem 0.4rem;
      text-decoration: none;
      color: inherit;
      border-radius: 8px;
    }}

    ul.archive-list a:hover {{
      background: #faf8f4;
    }}

    .date {{
      display: inline-block;
      font-size: 0.8rem;
      font-weight: 700;
      color: var(--accent);
      margin-bottom: 0.15rem;
    }}

    .item-title {{
      display: block;
      font-weight: 700;
      font-size: 1.02rem;
      color: #111827;
    }}

    .item-sub {{
      display: block;
      font-size: 0.86rem;
      color: var(--muted);
      margin-top: 0.1rem;
    }}

    footer {{
      text-align: center;
      color: var(--muted);
      font-size: 0.8rem;
      margin-top: 1.5rem;
    }}
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Daily US Workplace Icebreaker</h1>
      <p>毎朝7:00（JST）自動更新 — 米国で今話題の映画・ドラマ1本＋英語フレーズ＆語句解説</p>
    </header>

{latest_card}

    <section class="archive-section">
      <h3>アーカイブ一覧</h3>
      <ul class="archive-list">
{archive_html}
      </ul>
    </section>

    <footer>
      Last updated: {updated_label}
    </footer>
  </div>
</body>
</html>
"""
    INDEX_FILE.write_text(index_html, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate daily US Icebreaker topic.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate even if today's file already exists.",
    )
    parser.add_argument(
        "--rebuild-index-only",
        action="store_true",
        help="Only rebuild index.html from existing daily_topics/*.html files.",
    )
    args = parser.parse_args()

    if args.rebuild_index_only:
        rebuild_index()
        print("[info] Rebuilt index.html.")
        return 0

    date_str = today_jst().strftime("%Y-%m-%d")
    DAILY_DIR.mkdir(parents=True, exist_ok=True)
    md_path = DAILY_DIR / f"{date_str}_topic.md"
    html_path = DAILY_DIR / f"{date_str}_topic.html"

    force_env = os.environ.get("FORCE_REGENERATE", "").lower() in {"1", "true", "yes"}
    if html_path.exists() and not (args.force or force_env):
        print(f"[info] {html_path.name} already exists; rebuilding index.html and skipping API call.")
        rebuild_index()
        return 0

    recent_topics = load_recent_topics(days=30)
    topic_data = call_gemini(date_str, recent_topics)

    md_content = render_markdown(date_str, topic_data)
    html_content = render_topic_html(date_str, topic_data)

    md_path.write_text(md_content, encoding="utf-8")
    html_path.write_text(html_content, encoding="utf-8")
    update_past_topics(
        date_str,
        topic_data["original_title"].strip(),
        (topic_data.get("japanese_title") or "").strip(),
    )
    rebuild_index()

    print(f"[ok] Generated {md_path.relative_to(REPO_ROOT)} and {html_path.relative_to(REPO_ROOT)}")
    print(f"[ok] Selected title: {topic_data['original_title']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
