#!/usr/bin/env python3
"""Daily US Workplace Icebreaker generator for GitHub Actions + GitHub Pages.

Fetches trending US movies/TV shows via Gemini API with Google Search grounding,
avoids titles covered in the past 30 days (past_topics.md), writes both
daily_topics/YYYY-MM-DD_topic.md and daily_topics/YYYY-MM-DD_topic.html,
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

# Wait times (seconds) between retries when 429 RESOURCE_EXHAUSTED occurs.
SEARCH_RETRY_DELAYS = (30,)
FALLBACK_RETRY_DELAYS = (30, 60)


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


def build_prompt(date_str: str, recent_topics: list[str], use_search: bool = True) -> str:
    if recent_topics:
        exclusion_block = "\n".join(f"- {item}" for item in recent_topics)
    else:
        exclusion_block = "（なし）"

    if use_search:
        research_instruction = (
            "Google検索を使って、米国の最新ストリーミングチャート（FlixPatrol / Netflix Top 10 / "
            "HBO Max / Apple TV+ / Prime Video / Disney+）および最新の米国興行・エンタメニュースを調査し、"
            "今まさにアメリカの職場で話題になっている映画またはドラマを**1本だけ**選定してください。"
        )
        grounding_note = (
            "- 事実関係は必ずGoogle検索で裏付けを取り、存在しない作品や古い話題を最新のように書かないでください。"
        )
    else:
        research_instruction = (
            "米国の主要ストリーミングサービス（Netflix / HBO Max / Apple TV+ / Prime Video / Disney+）"
            "や米国興行・エンタメ界で近年・直近に大きな話題となっている映画またはドラマを、"
            "アメリカの職場で雑談ネタとして盛り上がりやすい観点から**1本だけ**選定してください。"
        )
        grounding_note = (
            "- 存在しない作品や架空の配信日・キャストを捏造せず、確実に実在する作品と広く知られている話題・評価に基づいて書いてください。"
        )

    return f"""あなたは米国駐在・外資系ビジネスパーソン向けのトレンドリサーチャー兼英語コーチです。
本日は {date_str}（日本時間）です。

{research_instruction}

【過去30日間に扱った作品（これらとは重複させないこと）】
{exclusion_block}

選定した作品について、SNS反応・ミーム・議論ポイント、および邦題・日本での配信／公開状況も踏まえたうえで、以下のJSONスキーマに厳密に従って日本語（英語フレーズ部分のみ自然なアメリカ英語）で出力してください。
前置きや説明文は書かず、有効なJSONオブジェクトのみを ```json ... ``` で囲んで返してください。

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
{grounding_note}
"""


def extract_json(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object from model text output."""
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
    data = json.loads(candidate)
    validate_topic_data(data)
    return data


def validate_topic_data(data: dict[str, Any]) -> None:
    required_top = [
        "original_title",
        "platform_status",
        "why_trending",
        "synopsis",
        "talking_points",
        "phrases",
    ]
    for key in required_top:
        if key not in data:
            raise ValueError(f"Missing required key: {key}")
    phrases = data["phrases"]
    for key in ("meeting_opener", "dinner_question", "reactions"):
        if key not in phrases:
            raise ValueError(f"Missing phrases.{key}")
    if not isinstance(phrases["reactions"], list) or len(phrases["reactions"]) < 2:
        raise ValueError("phrases.reactions must contain at least 2 items.")


def is_rate_limit_error(exc: Exception) -> bool:
    code = getattr(exc, "code", None)
    if code == 429:
        return True
    msg = str(exc)
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg


def compute_retry_wait(exc: Exception, default_seconds: int) -> int:
    """Use server-suggested retryDelay if present (clamped to 30-90s), else default."""
    msg = str(exc)
    match = re.search(r"(?:retryDelay['\"]?\s*[:=]\s*['\"]?|retry in\s+)(\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
    if match:
        suggested = int(float(match.group(1))) + 2
        return max(30, min(suggested, 90))
    return default_seconds


def generate_with_backoff(
    client: Any,
    model_name: str,
    contents: str,
    config: Any,
    retry_delays: tuple[int, ...],
    mode_label: str,
) -> str:
    """Call Gemini generate_content with 30-60s backoff on 429 RESOURCE_EXHAUSTED."""
    total_attempts = 1 + len(retry_delays)
    for attempt in range(total_attempts):
        try:
            print(
                f"[info] Calling {model_name} ({mode_label}, attempt {attempt + 1}/{total_attempts})"
            )
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=config,
            )
            if response.text:
                return response.text
            raise RuntimeError(f"Empty response from {model_name} ({mode_label})")
        except Exception as exc:  # noqa: BLE001
            if is_rate_limit_error(exc) and attempt < len(retry_delays):
                wait_sec = compute_retry_wait(exc, retry_delays[attempt])
                print(
                    f"[warn] 429 RESOURCE_EXHAUSTED on {model_name} ({mode_label}): {exc}\n"
                    f"[info] Waiting {wait_sec}s before retry...",
                    file=sys.stderr,
                )
                time.sleep(wait_sec)
                continue
            raise
    raise RuntimeError(f"Exhausted retries for {model_name} ({mode_label})")


def call_gemini(date_str: str, recent_topics: list[str]) -> dict[str, Any]:
    from google import genai
    from google.genai import types

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY environment variable is not set. "
            "Add it to GitHub Repository Secrets (Settings -> Secrets and variables -> Actions)."
        )

    client = genai.Client(api_key=api_key)

    env_model = os.environ.get("GEMINI_MODEL", "").strip()
    candidate_models = [env_model] + DEFAULT_MODELS if env_model else list(DEFAULT_MODELS)
    seen: set[str] = set()
    models_to_try = [m for m in candidate_models if m and not (m in seen or seen.add(m))]

    last_error: Exception | None = None
    raw_text: str | None = None
    used_model: str | None = None
    used_search = False

    # Pass 1: Try with Google Search grounding enabled.
    search_prompt = build_prompt(date_str, recent_topics, use_search=True)
    search_config = types.GenerateContentConfig(
        tools=[types.Tool(google_search=types.GoogleSearch())],
        temperature=0.4,
    )
    saw_search_rate_limit = False

    for model_name in models_to_try:
        try:
            raw_text = generate_with_backoff(
                client=client,
                model_name=model_name,
                contents=search_prompt,
                config=search_config,
                retry_delays=SEARCH_RETRY_DELAYS,
                mode_label="google_search=ON",
            )
            used_model = model_name
            used_search = True
            break
        except Exception as exc:  # noqa: BLE001
            if is_rate_limit_error(exc):
                saw_search_rate_limit = True
            print(
                f"[warn] Model {model_name} failed with google_search=ON: {exc}",
                file=sys.stderr,
            )
            last_error = exc

    # Pass 2: If Pass 1 failed (e.g., 429 due to free-tier Google Search grounding limits),
    # retry with Google Search grounding disabled and JSON output enforced.
    if not raw_text:
        if saw_search_rate_limit:
            print(
                "[info] 429 occurred with Google Search grounding; "
                "falling back to generation WITHOUT Google Search grounding.",
                file=sys.stderr,
            )
        else:
            print(
                "[info] Grounded generation failed; "
                "falling back to generation WITHOUT Google Search grounding.",
                file=sys.stderr,
            )

        fallback_prompt = build_prompt(date_str, recent_topics, use_search=False)
        fallback_config = types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.4,
        )

        for model_name in models_to_try:
            try:
                raw_text = generate_with_backoff(
                    client=client,
                    model_name=model_name,
                    contents=fallback_prompt,
                    config=fallback_config,
                    retry_delays=FALLBACK_RETRY_DELAYS,
                    mode_label="google_search=OFF",
                )
                used_model = model_name
                used_search = False
                break
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[warn] Model {model_name} failed with google_search=OFF: {exc}",
                    file=sys.stderr,
                )
                last_error = exc

    if not raw_text or not used_model:
        raise RuntimeError(f"All Gemini models failed. Last error: {last_error}")

    print(f"[info] Generation succeeded with {used_model} (google_search={'ON' if used_search else 'OFF'})")

    try:
        return extract_json(raw_text)
    except Exception as parse_err:  # noqa: BLE001
        print(f"[warn] Initial JSON parse failed ({parse_err}); attempting repair...", file=sys.stderr)
        repair_prompt = (
            "以下のテキストを、内容を変えずに有効な単一のJSONオブジェクトのみへ整形してください。"
            "余計な解説は出力せず、JSONだけを返してください。\n\n"
            f"{raw_text}"
        )
        repair_text = generate_with_backoff(
            client=client,
            model_name=used_model,
            contents=repair_prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
            ),
            retry_delays=FALLBACK_RETRY_DELAYS,
            mode_label="json_repair",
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

    def append_phrase(heading: str, item: dict[str, Any], heading_level: str = "###") -> None:
        lines.append(f"{heading_level} {heading}")
        lines.append(f"> \"{item['english'].strip().strip('\"')}\"")
        lines.append("")
        vocab = item.get("vocab") or []
        if vocab:
            lines.append("**語句・イディオム解説**")
            for entry in vocab:
                term = entry["term"].strip()
                meaning = entry["meaning"].strip()
                lines.append(f"- **`{term}`**：{meaning}")
            lines.append("")

    append_phrase("1. 会議冒頭で軽く振る一言（20秒で終わる表現）", phrases["meeting_opener"])
    append_phrase("2. ディナーで話を広げる質問（相手に語ってもらう表現）", phrases["dinner_question"])

    lines.append("### 3. 相手が熱く語ってくれたときの自然な相槌（2パターン）")
    lines.append("")
    for reaction in phrases["reactions"][:2]:
        label = reaction.get("label", "パターン").strip()
        append_phrase(label, reaction, heading_level="####")

    return "\n".join(lines).rstrip() + "\n"


def render_vocab_html(vocab: list[dict[str, Any]]) -> str:
    if not vocab:
        return ""
    items = []
    for entry in vocab:
        term = html.escape(entry["term"].strip())
        meaning = html.escape(entry["meaning"].strip())
        items.append(f'            <li><code class="term">{term}</code>：{meaning}</li>')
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
