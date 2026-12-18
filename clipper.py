import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import requests
import yt_dlp
from faster_whisper import WhisperModel
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

STATE_FILE = Path("processed.json")
WORK_DIR = Path("work")
COOKIES_FILE = WORK_DIR / "cookies.txt"
COOKIE_ALERT_FILE = WORK_DIR / "cookie_alert.txt"
AUTH_ALERT_FILE = WORK_DIR / "auth_alert.txt"

BERLIN_TZ = ZoneInfo("Europe/Berlin")

COOKIE_WARN_DAYS = 3
CRITICAL_AUTH_COOKIES = {
    "SID", "HSID", "SSID", "APISID", "SAPISID",
    "__Secure-1PSID", "__Secure-3PSID", "__Secure-1PAPISID", "__Secure-3PAPISID",
}

FRESH_DAYS = 5
MIN_DURATION_SEC = 120
MAX_DURATION_SEC = 2700  # 45 minutes max (prevents huge 3+ GB VOD downloads)

# Creators that speak Hindi/Hinglish and should post without bottom captions
HINDI_NO_CAPTION_IDS = {
    "UCwA3yPBSbZpwse6Q0aA2LPg",  # PAYAL GAMING
    "UCAov2BBv1ZJav0c_yHEciAw",  # Samay Raina
}

# Multi-part storytelling (Part 1 / Part 2 / Part 3 staggered 1h apart on same day)
STORYTELLING_MULTI_PART_HANDLES = {
    "UCAov2BBv1ZJav0c_yHEciAw",  # Samay Raina
    "samay raina",
    "@nasa",
    "nasa",
}

# Cron triggers run ~2h ahead of exact Berlin publishAt targets so GitHub drift never delays uploads
SCHEDULE_TO_SLOT = {
    "0 5 * * *": 1,    # 06:00 CET run -> publishAt 08:00 CET (Asmongold TV)
    "0 8 * * *": 2,    # 09:00 CET run -> publishAt 11:00 CET (PAYAL GAMING)
    "0 11 * * *": 3,   # 12:00 CET run -> publishAt 14:00 CET (Samay Raina)
    "0 14 * * *": 4,   # 15:00 CET run -> publishAt 17:00 CET (MrBeast)
    "0 17 * * *": 5,   # 18:00 CET run -> publishAt 20:00 CET (@NASA)
    "0 19 * * *": 6,   # 20:00 CET run -> publishAt 22:00 CET (IShowSpeed)
}

# Exact Berlin publish times (hour, minute) for each slot
SLOT_PUBLISH_TIME_BERLIN = {
    1: (8, 0),    # Asmongold TV
    2: (11, 0),   # PAYAL GAMING
    3: (14, 0),   # Samay Raina (Parts: 14:00, 15:00, 16:00)
    4: (17, 0),   # MrBeast
    5: (20, 0),   # @NASA (Parts: 20:00, 21:00, 22:00)
    6: (22, 0),   # IShowSpeed
}

# Fallback Slot 5 entry for @NASA if not yet added to SOURCE_CHANNELS_JSON
DEFAULT_SLOT5_ENTRY = {
    "slot": 5,
    "creator": "NASA",
    "handle": "@NASA",
    "channel_id": "",
    "language": "en",
    "captions": True,
}

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "so", "to", "of",
    "in", "on", "at", "by", "for", "with", "is", "are", "was", "were", "be",
    "it", "its", "this", "that", "as", "from",
}


def load_state() -> dict:
    if STATE_FILE.exists():
        raw = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return {"processed_ids": raw, "last_slot": 0, "creator_tier_toggle": {}}
        if isinstance(raw, dict):
            raw.setdefault("processed_ids", [])
            raw.setdefault("last_slot", 0)
            raw.setdefault("creator_tier_toggle", {})
            return raw
    return {"processed_ids": [], "last_slot": 0, "creator_tier_toggle": {}}


def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def get_target_clip_duration() -> tuple[int, int]:
    """Alternate between 30-45s on even days and 45-60s on odd days (Berlin date)."""
    day = datetime.now(BERLIN_TZ).day
    if day % 2 == 0:
        return (30, 45)
    return (45, 60)


def is_multipart_creator(channel: dict) -> bool:
    cid = str(channel.get("channel_id", "")).strip()
    name = str(channel.get("creator", "")).strip().lower()
    handle = str(channel.get("handle", "")).strip().lower()
    return (
        cid in STORYTELLING_MULTI_PART_HANDLES
        or name in STORYTELLING_MULTI_PART_HANDLES
        or handle in STORYTELLING_MULTI_PART_HANDLES
    )


def compute_publish_at_utc(slot: int, part_offset_hours: int = 0) -> str | None:
    """Return RFC 3339 UTC timestamp for the exact Berlin publishAt time + part offset."""
    if slot not in SLOT_PUBLISH_TIME_BERLIN:
        return None
    hour, minute = SLOT_PUBLISH_TIME_BERLIN[slot]
    now_berlin = datetime.now(BERLIN_TZ)
    target_berlin = now_berlin.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target_berlin <= now_berlin + timedelta(minutes=2):
        target_berlin = now_berlin + timedelta(minutes=5)
    target_berlin += timedelta(hours=part_offset_hours)
    return target_berlin.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_channel_id_from_handle(handle: str) -> str:
    """Resolve a YouTube @handle to its UC... channel ID via yt-dlp."""
    clean = handle if handle.startswith("@") else f"@{handle}"
    url = f"https://www.youtube.com/{clean}"
    try:
        with yt_dlp.YoutubeDL({"extract_flat": True, "playlistend": 1, "quiet": True}) as ydl:
            info = ydl.extract_info(url, download=False)
        cid = str((info or {}).get("channel_id") or "").strip()
        if cid.startswith("UC"):
            return cid
    except Exception as exc:
        print(f"Handle resolution warning for {clean}: {exc}")
    return ""


def get_creator_settings(channel: dict) -> tuple[str, bool]:
    channel_id = channel.get("channel_id", "").strip()
    is_hindi_creator = channel_id in HINDI_NO_CAPTION_IDS
    default_lang = "hi" if is_hindi_creator else "en"
    default_captions = not is_hindi_creator

    language = str(channel.get("language", default_lang)).strip() or default_lang
    include_captions = bool(channel.get("captions", default_captions))
    return language, include_captions


def ensure_caption_font() -> str:
    res = subprocess.run(
        ["fc-list", ":", "family"], capture_output=True, text=True, check=False
    )
    families = res.stdout or ""
    for candidate in ("Montserrat", "DejaVu Sans", "Liberation Sans"):
        if candidate in families:
            return candidate
    return "Liberation Sans"


def write_cookie_alert(message: str) -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    COOKIE_ALERT_FILE.write_text(message.strip() + "\n", encoding="utf-8")


def write_auth_alert(message: str) -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    AUTH_ALERT_FILE.write_text(message.strip() + "\n", encoding="utf-8")


def check_cookie_expiry(cookies_path: Path) -> None:
    now_ts = time.time()
    earliest_exp = None
    earliest_name = ""

    for raw_line in cookies_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 7:
            continue
        domain, _, _, _, exp_str, name, _ = parts[:7]
        if "youtube.com" not in domain and "google.com" not in domain:
            continue
        if name not in CRITICAL_AUTH_COOKIES:
            continue
        try:
            exp_ts = int(exp_str)
        except ValueError:
            continue
        if exp_ts > 0 and (earliest_exp is None or exp_ts < earliest_exp):
            earliest_exp = exp_ts
            earliest_name = name

    if earliest_exp is None:
        return

    days_left = (earliest_exp - now_ts) / 86400.0
    exp_date = datetime.fromtimestamp(earliest_exp, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"Cookie health check: earliest auth cookie ({earliest_name}) expires {exp_date} ({days_left:.1f} days left)")

    if days_left <= COOKIE_WARN_DAYS:
        status = "has expired" if days_left <= 0 else f"will expire in {max(0.1, days_left):.1f} days ({exp_date})"
        write_cookie_alert(
            f"Your YouTube authentication cookie (`{earliest_name}`) in `YT_COOKIES_TXT` {status}. "
            "Refresh it soon to keep automated Shorts uploads running without interruption."
        )


def prepare_cookies() -> Path | None:
    raw_cookies = os.environ.get("YT_COOKIES_TXT", "").strip()
    if not raw_cookies:
        write_cookie_alert("`YT_COOKIES_TXT` secret is empty. Add valid Netscape cookies to authenticate downloads.")
        return None
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    COOKIES_FILE.write_text(raw_cookies + "\n", encoding="utf-8")
    check_cookie_expiry(COOKIES_FILE)
    return COOKIES_FILE


def ensure_six_channels(channels: list[dict]) -> list[dict]:
    """Ensure @NASA is present in Slot 5 (and IShowSpeed in Slot 6) even before updating the secret."""
    has_nasa = any(
        "nasa" in str(c.get("creator", "")).lower()
        or "nasa" in str(c.get("handle", "")).lower()
        for c in channels
    )
    if has_nasa:
        return channels

    updated = []
    for idx, ch in enumerate(channels, start=1):
        copy_ch = dict(ch)
        if idx <= 4:
            copy_ch["slot"] = idx
            updated.append(copy_ch)
        else:
            copy_ch["slot"] = 6
            updated.append(copy_ch)

    slot5_entry = dict(DEFAULT_SLOT5_ENTRY)
    slot5_entry["slot"] = 5
    updated.append(slot5_entry)
    updated.sort(key=lambda x: int(x.get("slot", 99)))
    return updated


def resolve_target_channel(channels: list[dict], state: dict) -> tuple[dict, int]:
    total = len(channels)
    if total == 0:
        raise RuntimeError("SOURCE_CHANNELS_JSON is empty.")

    sched = os.environ.get("TRIGGER_SCHEDULE", "").strip()
    manual = os.environ.get("MANUAL_SLOT", "").strip().lower()

    if sched in SCHEDULE_TO_SLOT:
        slot = SCHEDULE_TO_SLOT[sched]
    elif manual.isdigit() and 1 <= int(manual) <= total:
        slot = int(manual)
    else:
        last_slot = int(state.get("last_slot", 0) or 0)
        slot = (last_slot % total) + 1

    for idx, ch in enumerate(channels, start=1):
        if int(ch.get("slot", idx)) == slot:
            return ch, slot

    bounded = ((slot - 1) % total) + 1
    return channels[bounded - 1], bounded


def fetch_rss_videos(channel_id: str, creator_name: str, processed_set: set[str]) -> list[dict]:
    dot = "."
    feed_url = "https://www" + dot + "youtube" + dot + "com/feeds/videos" + dot + "xml?channel_id=" + channel_id
    watch_base = "https://www" + dot + "youtube" + dot + "com/watch?v="
    ns = {
        "atom": "http://www" + dot + "w3" + dot + "org/2005/Atom",
        "yt": "http://www" + dot + "youtube" + dot + "com/xml/schemas/2015",
        "media": "http://search" + dot + "yahoo" + dot + "com/mrss/",
    }

    resp = requests.get(feed_url, timeout=30)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)

    feed_author = root.findtext("atom:author/atom:name", default="", namespaces=ns).strip()
    resolved_creator = creator_name or feed_author
    now_utc = datetime.now(timezone.utc)
    cutoff_fresh = now_utc - timedelta(days=FRESH_DAYS)

    items = []
    for entry in root.findall("atom:entry", ns):
        vid_id = entry.findtext("yt:videoId", default="", namespaces=ns).strip()
        title = entry.findtext("atom:title", default="", namespaces=ns).strip()
        published_str = entry.findtext("atom:published", default="", namespaces=ns).strip()
        link_el = entry.find("atom:link", ns)
        href = link_el.attrib.get("href", "") if link_el is not None else ""

        if not vid_id or vid_id in processed_set or "/shorts/" in href:
            continue

        stats_el = entry.find("media:group/media:community/media:statistics", ns)
        views = int(stats_el.attrib.get("views", 0)) if stats_el is not None else 0

        pub_dt = None
        if published_str:
            try:
                pub_dt = datetime.fromisoformat(published_str.replace("Z", "+00:00"))
            except ValueError:
                pub_dt = None

        is_fresh = bool(pub_dt and pub_dt >= cutoff_fresh)
        items.append({
            "id": vid_id,
            "title": title or vid_id,
            "creator": resolved_creator,
            "source_url": watch_base + vid_id,
            "views": views,
            "published_ts": pub_dt.timestamp() if pub_dt else 0.0,
            "tier": "fresh" if is_fresh else "recent_viral",
        })
    return items


def fetch_archive_viral_videos(
    channel_id: str, creator_name: str, processed_set: set[str]
) -> list[dict]:
    dot = "."
    tabs = [
        f"https://www{dot}youtube{dot}com/channel/{channel_id}/videos",
        f"https://www{dot}youtube{dot}com/channel/{channel_id}/streams",
    ]
    watch_base = f"https://www{dot}youtube{dot}com/watch?v="

    ydl_opts = {
        "extract_flat": True,
        "playlistend": 35,
        "quiet": True,
        "no_warnings": True,
    }

    seen_ids = set()
    archive = []
    for tab_url in tabs:
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(tab_url, download=False)
            entries = (info or {}).get("entries") or []
            for entry in entries:
                if not entry:
                    continue
                vid_id = str(entry.get("id", "")).strip()
                if not vid_id or vid_id in processed_set or vid_id in seen_ids:
                    continue
                duration = entry.get("duration")
                if duration is not None and (duration < MIN_DURATION_SEC or duration > MAX_DURATION_SEC):
                    continue
                seen_ids.add(vid_id)
                archive.append({
                    "id": vid_id,
                    "title": (entry.get("title") or vid_id).strip(),
                    "creator": creator_name,
                    "source_url": watch_base + vid_id,
                    "views": int(entry.get("view_count") or 0),
                    "published_ts": 0.0,
                    "tier": "archive_viral",
                })
        except Exception as exc:
            print(f"Tab scan skipped ({tab_url}): {exc}")

    archive.sort(key=lambda x: x["views"], reverse=True)
    return archive


def build_creator_candidate_queue(channel: dict, state: dict) -> tuple[list[dict], str]:
    channel_id = channel["channel_id"].strip()
    creator_name = channel.get("creator", "").strip()
    processed_set = set(state.get("processed_ids", []))

    rss_items = fetch_rss_videos(channel_id, creator_name, processed_set)
    fresh = sorted(
        [x for x in rss_items if x["tier"] == "fresh"],
        key=lambda x: x["published_ts"],
        reverse=True,
    )
    recent_viral = sorted(
        [x for x in rss_items if x["tier"] == "recent_viral"],
        key=lambda x: x["views"],
        reverse=True,
    )

    rss_ids = {x["id"] for x in rss_items}
    archive_viral = [
        x for x in fetch_archive_viral_videos(channel_id, creator_name, processed_set)
        if x["id"] not in rss_ids
    ]

    toggles = state.setdefault("creator_tier_toggle", {})
    last_mode = toggles.get(channel_id, "archive_viral")
    prefer_archive = last_mode == "recent_viral"

    if prefer_archive:
        secondary = archive_viral + recent_viral
        next_mode = "archive_viral" if archive_viral else "recent_viral"
    else:
        secondary = recent_viral + archive_viral
        next_mode = "recent_viral" if recent_viral else "archive_viral"

    queue = fresh + secondary
    if fresh:
        next_mode = "fresh"

    print(
        f"[{creator_name}] Pool -> fresh: {len(fresh)}, recent_viral: {len(recent_viral)}, "
        f"archive_viral: {len(archive_viral)} (mode: {next_mode})"
    )
    return queue, next_mode


def download_youtube_video(video_url: str, dest: Path, cookies_path: Path | None) -> Path:
    """Multi-strategy yt-dlp downloader that bypasses most GitHub runner 403/SABR blocks."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    has_cookies = bool(cookies_path and cookies_path.exists())

    strategies = []
    if has_cookies:
        strategies.extend([
            {"use_cookies": True, "clients": ["web_safari", "ios", "mweb"], "label": "cookies+web_safari/ios"},
            {"use_cookies": True, "clients": ["tv_embedded", "mweb"], "label": "cookies+tv_embedded"},
        ])
    strategies.extend([
        {"use_cookies": False, "clients": ["ios", "android_vr", "tv"], "label": "no-cookies+ios/android_vr"},
        {"use_cookies": False, "clients": ["mweb", "web_safari"], "label": "no-cookies+mweb"},
    ])

    last_exc = None
    bot_rejected = False

    for strat in strategies:
        if dest.exists():
            try:
                dest.unlink()
            except OSError:
                pass

        opts = {
            "format": "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720]/best",
            "merge_output_format": "mp4",
            "outtmpl": str(dest),
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "sleep_requests": 1,
            "retries": 2,
            "fragment_retries": 2,
            "max_filesize": 400 * 1024 * 1024,  # Skip anything larger than 400 MB
            "extractor_args": {"youtube": {"player_client": strat["clients"]}},
            "match_filter": yt_dlp.utils.match_filter_func(
                f"!is_live & duration >= {MIN_DURATION_SEC} & duration <= {MAX_DURATION_SEC}"
            ),
        }
        if strat["use_cookies"] and cookies_path:
            opts["cookiefile"] = str(cookies_path)

        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([video_url])
            if dest.exists() and dest.stat().st_size > 100_000:
                print(f"Downloaded successfully via [{strat['label']}]")
                return dest
            # If no exception was thrown and file doesn't exist, it was cleanly filtered out
            raise RuntimeError(
                f"Filtered out (live stream, >400MB, or outside 2m-45m duration): {video_url}"
            )
        except Exception as exc:
            msg = str(exc).lower()
            last_exc = exc
            if "filtered out" in msg or "live event will begin" in msg or "premiere" in msg:
                raise
            if "sign in to confirm" in msg or "not a bot" in msg:
                if strat["use_cookies"]:
                    bot_rejected = True
                print(f"Strategy [{strat['label']}] hit bot check — trying next strategy...")
                continue
            if "403" in msg or "forbidden" in msg or "requested format is not available" in msg:
                print(f"Strategy [{strat['label']}] hit 403/format error — trying next strategy...")
                continue
            print(f"Strategy [{strat['label']}] warning: {exc}")
            continue

    if bot_rejected and not dest.exists():
        write_cookie_alert(
            "YouTube rejected `YT_COOKIES_TXT` with a bot-verification prompt during download. "
            "Please export fresh cookies and update the `YT_COOKIES_TXT` secret."
        )
    if last_exc:
        raise last_exc
    raise RuntimeError(f"All download strategies failed for {video_url}")


def transcribe(
    video_path: Path, language: str = "en", need_word_timestamps: bool = True
) -> list[dict]:
    model = WhisperModel("base", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(
        str(video_path),
        language=language,
        task="transcribe",
        vad_filter=True,
        word_timestamps=need_word_timestamps,
    )
    result = []
    for s in segments:
        text = s.text.strip()
        if not text:
            continue
        words = []
        if need_word_timestamps and getattr(s, "words", None):
            for w in s.words:
                w_text = w.word.strip()
                if w_text:
                    words.append({
                        "word": w_text,
                        "start": round(float(w.start), 2),
                        "end": round(float(w.end), 2),
                    })
        result.append({
            "start": round(float(s.start), 2),
            "end": round(float(s.end), 2),
            "text": text,
            "words": words,
        })
    return result


def discover_flash_models(client: genai.Client) -> list[str]:
    discovered = []
    try:
        for m in client.models.list():
            name = (getattr(m, "name", "") or "").replace("models/", "")
            methods = (
                getattr(m, "supported_generation_methods", None)
                or getattr(m, "supported_actions", None)
                or []
            )
            low = name.lower()
            if "flash" in low and all(x not in low for x in ("image", "audio", "tts", "thinking", "exp")):
                if not methods or "generateContent" in methods:
                    discovered.append(name)
    except Exception as exc:
        print(f"Live model discovery skipped: {exc}")

    discovered.sort(reverse=True)
    for fallback in ("gemini-3.5-flash-lite", "gemini-2.5-flash", "gemini-2.0-flash"):
        if fallback not in discovered:
            discovered.append(fallback)
    return discovered[:5]


def heuristic_fallback_clip(
    transcript: list[dict], source_title: str, creator_name: str, min_sec: int, max_sec: int
) -> list[dict]:
    total_end = transcript[-1]["end"]
    if total_end <= max_sec:
        start_t = transcript[0]["start"]
        end_t = total_end
    else:
        best_score = -1.0
        best_start = transcript[0]["start"]
        best_end = min(total_end, best_start + max_sec)
        for i, seg in enumerate(transcript):
            w_start = seg["start"]
            if w_start + min_sec > total_end:
                break
            w_end = min(total_end, w_start + max_sec)
            window_text = " ".join(
                s["text"] for s in transcript[i:] if s["start"] < w_end
            )
            excitement = window_text.count("!") * 15 + window_text.count("?") * 10
            score = len(window_text) + excitement
            if score > best_score:
                best_score = score
                best_start = w_start
                best_end = w_end
        start_t, end_t = round(best_start, 2), round(best_end, 2)

    clean_title = re.sub(r"\s+", " ", source_title).strip()[:75] or f"{creator_name} Best Moment"
    creator_tag = "#" + re.sub(r"[^a-zA-Z0-9]", "", creator_name or "Creator")
    return [{
        "start": start_t,
        "end": end_t,
        "hook_banner": "WAIT FOR THE ENDING",
        "title": clean_title,
        "description": f"Unmissable highlight moment from {creator_name}. Watch till the end for the best reaction.",
        "hashtags": [creator_tag, "#Highlights", "#ViralShorts", "#Trending", "#MustWatch", "#Shorts"],
    }]


def pick_clips(
    transcript: list[dict],
    source_title: str,
    creator_name: str,
    language: str = "en",
    min_sec: int = 35,
    max_sec: int = 55,
    allow_multipart: bool = False,
) -> list[dict]:
    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"].strip(),
        http_options={"api_version": "v1beta"},
    )
    compact_transcript = [
        {"start": seg["start"], "end": seg["end"], "text": seg["text"]}
        for seg in transcript
    ]

    lang_rule = ""
    if language != "en":
        lang_rule = (
            "IMPORTANT: The transcript is in the creator's native language (Hindi/Hinglish). "
            "Judge comedy punchlines, crowd reactions, gaming clutches, and 'wow' moments directly in Hindi/Hinglish—do NOT prefer English lines over Hindi lines. "
            "Write hook_banner, title, and description in punchy, natural English/Hinglish for high CTR.\n"
        )

    if allow_multipart:
        multipart_rule = (
            "MULTI-PART STORYTELLING OPTION: If this transcript contains a compelling continuous story "
            f"that genuinely needs 2 or 3 consecutive parts of {min_sec}-{max_sec}s each to finish properly, "
            'return up to 3 objects in the "clips" array and label titles with "(Part 1)", "(Part 2)", "(Part 3)". '
            "Otherwise, return just 1 standalone clip in the array.\n"
        )
    else:
        multipart_rule = 'Return EXACTLY 1 standalone clip in the "clips" array.\n'

    prompt = f"""
Pick the best high-retention segment ({min_sec} to {max_sec} seconds each) from this transcript for YouTube Shorts.
Start on a strong curiosity hook in the first 3 seconds and end on a complete, satisfying thought.
{lang_rule}{multipart_rule}Analyze what actually happens in each clip and generate 7 unique, high-reach hashtags tailored to the clip's exact topic, emotion, creator, and viral Shorts discovery.
Do NOT include any uploader personal names in any field.

Creator: {creator_name}
Source title: {source_title}

Return ONLY valid JSON matching this schema:
{{
  "clips": [
    {{
      "start": 10.0,
      "end": 52.5,
      "hook_banner": "4 TO 6 WORD CURIOSITY HEADLINE",
      "title": "Punchy High-CTR Short Title",
      "description": "2-sentence engaging summary of the key moment.",
      "hashtags": ["#SpecificTopicTag", "#ActionOrEmotionTag", "#CreatorTag", "#NicheCommunityTag", "#ViralShorts", "#Trending", "#Shorts"]
    }}
  ]
}}

Transcript:
{json.dumps(compact_transcript, ensure_ascii=False)}
"""
    models = discover_flash_models(client)
    print(f"Active Gemini model rotation: {models} | Target duration: {min_sec}-{max_sec}s | Multi-part: {allow_multipart}")

    for model_name in models:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.45,
                ),
            )
            text = resp.text.strip()
            if text.startswith("```"):
                text = text.strip("`")
                if text.startswith("json"):
                    text = text[4:].strip()
            parsed = json.loads(text)
            clips = parsed.get("clips") if isinstance(parsed, dict) else None
            if not clips and isinstance(parsed, dict) and "start" in parsed and "end" in parsed:
                clips = [parsed]
            valid = [c for c in (clips or []) if float(c.get("end", 0)) > float(c.get("start", 0))]
            if valid:
                return valid[:3] if allow_multipart else valid[:1]
        except genai_errors.APIError as exc:
            print(f"Gemini {model_name} error ({exc.code}), moving to next model...")
            if exc.code in (404, 429):
                continue
            time.sleep(5)
        except Exception as exc:
            print(f"Gemini {model_name} parse/network warning: {exc}")
            continue

    print("All Gemini models temporarily unavailable — using self-healing transcript highlight selector.")
    return heuristic_fallback_clip(transcript, source_title, creator_name, min_sec, max_sec)


def normalize_hashtags(raw_tags: list[str] | None, creator: str) -> list[str]:
    seen = set()
    cleaned = []

    def add_tag(val: str) -> None:
        alnum = re.sub(r"[^a-zA-Z0-9]", "", val.lstrip("#"))
        if not alnum:
            return
        key = alnum.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(f"#{alnum}")

    for t in raw_tags or []:
        add_tag(str(t))
    if creator:
        add_tag(creator)
    add_tag("Shorts")
    return cleaned[:9]


def format_caption_line(words: list[str]) -> str:
    cleaned = [w.replace("{", "(").replace("}", ")") for w in words if w.strip()]
    if not cleaned:
        return ""
    cleaned[-1] = re.sub(r"[.,;:]+$", "", cleaned[-1])
    if not cleaned[-1]:
        cleaned.pop()
    if not cleaned:
        return ""

    anim_tag = r"{\fscx90\fscy90\t(0,75,\fscx103\fscy103)\t(75,130,\fscx100\fscy100)}"
    if len(cleaned) == 1:
        word = cleaned[0]
        if word.endswith(("!", "?")):
            return anim_tag + r"{\c&H0018D8FF&}" + word + r"{\c&H00FFFFFF&}"
        return anim_tag + word

    best_idx = max(
        range(len(cleaned)),
        key=lambda i: (
            re.sub(r"[^a-zA-Z0-9]", "", cleaned[i]).lower() not in STOPWORDS,
            len(re.sub(r"[^a-zA-Z0-9]", "", cleaned[i])),
        ),
    )
    styled_words = []
    for idx, word in enumerate(cleaned):
        if idx == best_idx:
            styled_words.append(r"{\c&H0018D8FF&}" + word + r"{\c&H00FFFFFF&}")
        else:
            styled_words.append(word)
    return anim_tag + " ".join(styled_words)


def build_ass(
    transcript: list[dict],
    start: float,
    end: float,
    hook_banner: str,
    ass_path: Path,
    include_captions: bool = True,
) -> None:
    def fmt(sec: float) -> str:
        total_cs = max(0, int(round(sec * 100)))
        cs = total_cs % 100
        total_s = total_cs // 100
        s = total_s % 60
        m = (total_s // 60) % 60
        h = total_s // 3600
        return f"{h}:{m:02}:{s:02}.{cs:02}"

    clip_len = max(0.1, end - start)
    font_name = ensure_caption_font()
    # BorderStyle=1 on BOTH styles -> crisp extra-bold outline + drop shadow with NO black background box
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},70,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0.5,0,1,5.5,2.5,2,70,70,420,1
Style: HookBanner,{font_name},56,&H0018D8FF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,1.0,0,1,5.0,2.5,8,80,80,260,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    clean_banner = hook_banner.strip().upper().replace("{", "(").replace("}", ")")
    if clean_banner:
        events.append(f"Dialogue: 1,0:00:00.00,{fmt(clip_len)},HookBanner,,0,0,0,,{clean_banner}")

    if include_captions:
        word_items = []
        for seg in transcript:
            if seg["end"] <= start or seg["start"] >= end:
                continue
            seg_words = seg.get("words") or []
            if seg_words:
                for w in seg_words:
                    if w["end"] <= start or w["start"] >= end:
                        continue
                    word_items.append({
                        "word": w["word"],
                        "start": max(0.0, w["start"] - start),
                        "end": min(clip_len, w["end"] - start),
                    })
            else:
                tokens = seg["text"].split()
                if not tokens:
                    continue
                r_start = max(0.0, seg["start"] - start)
                r_end = min(clip_len, seg["end"] - start)
                step = (r_end - r_start) / len(tokens)
                for idx, tok in enumerate(tokens):
                    word_items.append({
                        "word": tok,
                        "start": r_start + idx * step,
                        "end": r_start + (idx + 1) * step,
                    })

        chunks = []
        buf = []
        for item in word_items:
            if item["end"] <= item["start"]:
                continue
            buf.append(item)
            joined = " ".join(x["word"] for x in buf)
            ends_phrase = item["word"][-1] in ".?!,;:"
            if len(buf) >= 3 or len(joined) >= 18 or ends_phrase:
                chunks.append({
                    "start": buf[0]["start"],
                    "end": buf[-1]["end"],
                    "words": [x["word"] for x in buf],
                })
                buf = []
        if buf:
            chunks.append({
                "start": buf[0]["start"],
                "end": buf[-1]["end"],
                "words": [x["word"] for x in buf],
            })

        for idx, ch in enumerate(chunks):
            c_start = ch["start"]
            next_start = chunks[idx + 1]["start"] if idx + 1 < len(chunks) else clip_len
            c_end = min(next_start, max(ch["end"], c_start + 0.18))
            if c_end <= c_start:
                continue
            styled_line = format_caption_line(ch["words"])
            if styled_line:
                events.append(f"Dialogue: 0,{fmt(c_start)},{fmt(c_end)},Default,,0,0,0,,{styled_line}")

    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def render_short(src_video: Path, ass_path: Path, out_mp4: Path, start: float, end: float) -> None:
    """Full-screen 9:16 zoom-to-fill crop with burned-in clean sans-serif ASS overlays."""
    duration = round(end - start, 2)
    vf = (
        f"scale=1080:1920:force_original_aspect_ratio=increase,"
        f"crop=1080:1920,"
        f"ass='{ass_path.as_posix()}'"
    )
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-t", str(duration),
        "-i", str(src_video),
        "-vf", vf,
        "-map", "0:v:0", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
        "-c:a", "aac", "-b:a", "128k",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)


def build_description(
    summary: str,
    creator: str = "",
    source_url: str = "",
    hashtags: list[str] | None = None,
) -> str:
    credit_name = creator.strip() or "the original creator"
    tag_line = " ".join(hashtags or ["#Shorts"])

    if "nasa" in credit_name.lower():
        lines = [
            summary.strip(),
            "",
            "Video/Imagery Credit: NASA",
        ]
        if source_url.strip():
            lines.append(f"Source: {source_url.strip()}")
        lines.extend([
            "",
            "Note: NASA media is used for informational/educational purposes in accordance with NASA Media Usage Guidelines. "
            "This channel is not affiliated with or endorsed by NASA.",
            "",
            tag_line,
        ])
        return "\n".join(lines).strip()

    lines = [
        summary.strip(),
        "",
        f"Credits: Original video by {credit_name}",
    ]
    if source_url.strip():
        lines.append(f"Watch full video: {source_url.strip()}")
    lines.extend([
        "",
        f"Copyright Disclaimer: All rights and credit for the original footage belong to {credit_name}. "
        "This clip is shared under Fair Use (Section 107 of the Copyright Act 1976) for commentary, "
        "education, and transformational highlight purposes. No copyright infringement is intended.",
        "",
        tag_line,
    ])
    return "\n".join(lines).strip()


def upload_to_youtube(
    mp4_path: Path,
    title: str,
    description: str,
    creator: str = "",
    source_url: str = "",
    hashtags: list[str] | None = None,
    default_audio_lang: str = "en",
    privacy: str = "private",
    publish_at_utc: str | None = None,
) -> str:
    dot = "."
    token_endpoint = "https://oauth2" + dot + "googleapis" + dot + "com/token"
    upload_scope = "https://www" + dot + "googleapis" + dot + "com/auth/youtube" + dot + "upload"

    creds = Credentials(
        token=None,
        refresh_token=os.environ["YT_REFRESH_TOKEN"].strip(),
        token_uri=token_endpoint,
        client_id=os.environ["YT_CLIENT_ID"].strip(),
        client_secret=os.environ["YT_CLIENT_SECRET"].strip(),
        scopes=[upload_scope],
    )
    youtube = build("youtube", "v3", credentials=creds)

    clean_tags = normalize_hashtags(hashtags, creator)
    short_title = title if "#Shorts" in title else f"{title} #Shorts"
    full_desc = build_description(
        description, creator=creator, source_url=source_url, hashtags=clean_tags
    )
    api_tags = [t.lstrip("#") for t in clean_tags]
    if creator and creator not in api_tags:
        api_tags.append(creator)

    status_body = {
        "privacyStatus": "private" if publish_at_utc else privacy,
        "selfDeclaredMadeForKids": False,
    }
    if publish_at_utc:
        status_body["publishAt"] = publish_at_utc

    body = {
        "snippet": {
            "title": short_title[:100],
            "description": full_desc,
            "tags": api_tags[:15],
            "categoryId": "24",
            "defaultAudioLanguage": default_audio_lang,
        },
        "status": status_body,
    }

    media = MediaFileUpload(str(mp4_path), mimetype="video/mp4", resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        _, response = request.next_chunk()
    return response["id"]


def main() -> None:
    raw_channels = os.environ.get("SOURCE_CHANNELS_JSON", "[]").strip()
    channels = ensure_six_channels(json.loads(raw_channels))
    state = load_state()
    privacy = os.environ.get("YT_PRIVACY_STATUS", "public").strip() or "public"
    cookies_path = prepare_cookies()

    target_channel, active_slot = resolve_target_channel(channels, state)
    creator_name = target_channel.get("creator", "").strip()

    if not target_channel.get("channel_id", "").strip() and target_channel.get("handle"):
        resolved_id = resolve_channel_id_from_handle(target_channel["handle"])
        if not resolved_id:
            print(f"ERROR: Could not resolve channel_id for {target_channel['handle']}.")
            sys.exit(1)
        target_channel["channel_id"] = resolved_id

    lang_code, include_captions = get_creator_settings(target_channel)
    min_sec, max_sec = get_target_clip_duration()
    allow_multipart = is_multipart_creator(target_channel)

    print(
        f"Active Slot {active_slot} -> Creator: {creator_name} | Lang: {lang_code} | "
        f"Captions: {include_captions} | Clip len: {min_sec}-{max_sec}s | Multi-part: {allow_multipart}"
    )

    candidates, used_mode = build_creator_candidate_queue(target_channel, state)
    if not candidates:
        print(f"No unprocessed videos found for {creator_name}")
        sys.exit(1)

    uploaded = False
    for item in candidates:
        vid_id = item["id"]
        src_file = WORK_DIR / f"{vid_id}.mp4"
        temp_files = [src_file]

        try:
            src_file = download_youtube_video(item["source_url"], src_file, cookies_path)
            transcript = transcribe(
                src_file, language=lang_code, need_word_timestamps=include_captions
            )
            if not transcript:
                print(f"Skipping {vid_id}: empty transcript")
                continue

            clips = pick_clips(
                transcript,
                item.get("title", vid_id),
                creator_name,
                language=lang_code,
                min_sec=min_sec,
                max_sec=max_sec,
                allow_multipart=allow_multipart,
            )
            if not clips:
                print(f"Skipping {vid_id}: no valid clips returned")
                continue

            total_parts = len(clips)
            for part_idx, clip in enumerate(clips, start=1):
                start, end = float(clip["start"]), float(clip["end"])
                if end <= start:
                    continue

                ass_path = WORK_DIR / f"{vid_id}_p{part_idx}.ass"
                out_mp4 = WORK_DIR / f"{vid_id}_p{part_idx}_short.mp4"
                temp_files.extend([ass_path, out_mp4])

                build_ass(
                    transcript,
                    start,
                    end,
                    clip.get("hook_banner", ""),
                    ass_path,
                    include_captions=include_captions,
                )
                render_short(src_file, ass_path, out_mp4, start, end)

                title = clip["title"]
                if total_parts > 1 and f"part {part_idx}" not in title.lower():
                    title = f"{title} (Part {part_idx}/{total_parts})"

                publish_at = compute_publish_at_utc(active_slot, part_offset_hours=part_idx - 1)
                yt_id = upload_to_youtube(
                    out_mp4,
                    title,
                    clip["description"],
                    creator=creator_name,
                    source_url=item.get("source_url", ""),
                    hashtags=clip.get("hashtags", []),
                    default_audio_lang=lang_code,
                    privacy=privacy,
                    publish_at_utc=publish_at,
                )
                print(
                    f"Uploaded Short ID: {yt_id} | Part {part_idx}/{total_parts} | "
                    f"publishAt: {publish_at or 'immediate'} | Slot {active_slot} ({creator_name}) | Source: {vid_id}"
                )

            state["processed_ids"].append(vid_id)
            state["last_slot"] = active_slot
            if used_mode in ("recent_viral", "archive_viral"):
                state["creator_tier_toggle"][target_channel["channel_id"].strip()] = used_mode
            save_state(state)
            uploaded = True
            break
        except Exception as exc:
            err_msg = str(exc)
            print(f"Skipping {vid_id} ({item.get('tier')}): {err_msg}")
            low = err_msg.lower()
            if "invalid_grant" in low or "unauthorized_client" in low or "token has been expired" in low:
                write_auth_alert(err_msg)
                print("ERROR: YT_REFRESH_TOKEN rejected by Google OAuth. Stopping immediately to prevent runaway loop.")
                break
            continue
        finally:
            for tmp in temp_files:
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass

    if not uploaded:
        print(f"ERROR: Could not upload any clip for {creator_name}.")
        sys.exit(1)


if __name__ == "__main__":
    main()
