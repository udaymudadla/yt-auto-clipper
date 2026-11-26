import json
import os
import re
import subprocess
from pathlib import Path
import requests
from faster_whisper import WhisperModel
from google import genai
from google.genai import types
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

STATE_FILE = Path("processed.json")
WORK_DIR = Path("work")

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "so", "to", "of",
    "in", "on", "at", "by", "for", "with", "is", "are", "was", "were", "be",
    "it", "its", "this", "that", "as", "from",
}


def load_processed() -> list[str]:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return []


def save_processed(items: list[str]) -> None:
    STATE_FILE.write_text(json.dumps(items, indent=2), encoding="utf-8")


def ensure_caption_font() -> str:
    def installed_families() -> str:
        res = subprocess.run(
            ["fc-list", ":", "family"], capture_output=True, text=True, check=False
        )
        return res.stdout or ""

    families = installed_families()
    if "Montserrat" not in families:
        subprocess.run(
            ["sudo", "apt-get", "update", "-qq"],
            capture_output=True,
            timeout=60,
            check=False,
        )
        subprocess.run(
            ["sudo", "apt-get", "install", "-y", "-qq", "fonts-montserrat"],
            capture_output=True,
            timeout=60,
            check=False,
        )
        families = installed_families()

    for candidate in ("Montserrat", "DejaVu Sans", "Liberation Sans"):
        if candidate in families:
            return candidate
    return "Liberation Sans"


def download_source(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0"}
    gh_token = os.environ.get("GITHUB_TOKEN", "").strip()

    match = re.match(
        r"^https?://github\.com/([^/]+)/([^/]+)/releases/download/([^/]+)/(.+)$",
        url.strip(),
    )
    if match and gh_token:
        owner, repo, tag, asset_name = match.groups()
        api_headers = {
            "Authorization": f"Bearer {gh_token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        rel_resp = requests.get(
            f"https://api.github.com/repos/{owner}/{repo}/releases/tags/{tag}",
            headers=api_headers,
            timeout=60,
        )
        rel_resp.raise_for_status()
        assets = rel_resp.json().get("assets", [])
        asset = next((a for a in assets if a.get("name") == asset_name), None)
        if asset and asset.get("url"):
            dl_headers = {
                "Authorization": f"Bearer {gh_token}",
                "Accept": "application/octet-stream",
            }
            with requests.get(
                asset["url"], headers=dl_headers, stream=True, allow_redirects=True, timeout=180
            ) as resp:
                resp.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=262144):
                        if chunk:
                            f.write(chunk)
            return dest

    if gh_token and "github.com" in url:
        headers["Authorization"] = f"Bearer {gh_token}"
        headers["Accept"] = "application/octet-stream"

    with requests.get(url.strip(), headers=headers, stream=True, allow_redirects=True, timeout=180) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=262144):
                if chunk:
                    f.write(chunk)
    return dest


def transcribe(video_path: Path) -> list[dict]:
    model = WhisperModel("base", device="cpu", compute_type="int8")
    segments, _ = model.transcribe(str(video_path), vad_filter=True, word_timestamps=True)
    result = []
    for s in segments:
        text = s.text.strip()
        if not text:
            continue
        words = []
        if getattr(s, "words", None):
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


def pick_clip(transcript: list[dict], source_title: str) -> dict:
    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"].strip(),
        http_options={"api_version": "v1beta"},
    )
    compact_transcript = [
        {"start": seg["start"], "end": seg["end"], "text": seg["text"]}
        for seg in transcript
    ]
    prompt = f"""
Pick ONE high-retention standalone segment (45 to 75 seconds) from this transcript for a YouTube Short.
Start on a strong hook in the first 3 seconds and end on a complete sentence.
Source title: {source_title}

Return ONLY valid JSON matching this schema:
{{"start": 10.0, "end": 68.5, "title": "Punchy Short Title", "description": "2-sentence summary"}}

Transcript:
{json.dumps(compact_transcript)}
"""
    resp = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.3,
        ),
    )
    text = resp.text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:].strip()
    return json.loads(text)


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


def build_ass(transcript: list[dict], start: float, end: float, ass_path: Path) -> None:
    def fmt(sec: float) -> str:
        total_cs = max(0, int(round(sec * 100)))
        cs = total_cs % 100
        total_s = total_cs // 100
        s = total_s % 60
        m = (total_s // 60) % 60
        h = total_s // 3600
        return f"{h}:{m:02}:{s:02}.{cs:02}"

    clip_len = max(0.1, end - start)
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

    font_name = ensure_caption_font()
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font_name},66,&H00FFFFFF,&H000000FF,&H000A0A0A,&H90000000,-1,0,0,0,100,100,0.5,0,1,4.5,2.5,2,70,70,520,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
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
    duration = round(end - start, 2)
    vf = (
        f"[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=20:5[bg];"
        f"[0:v]scale=1080:-2:force_original_aspect_ratio=decrease[fg];"
        f"[bg][fg]overlay=(W-w)/2:(H-h)/2,"
        f"ass='{ass_path.as_posix()}'[v]"
    )
    cmd = [
        "ffmpeg", "-y",
        "-ss", str(start),
        "-t", str(duration),
        "-i", str(src_video),
        "-filter_complex", vf,
        "-map", "[v]", "-map", "0:a?",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-c:a", "aac", "-b:a", "128k",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True)


def upload_to_youtube(mp4_path: Path, title: str, description: str, attribution: str, privacy: str = "private") -> str:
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

    short_title = title if "#Shorts" in title else f"{title} #Shorts"
    full_desc = f"{description}\n\n{attribution}\n\n#Shorts".strip()
    body = {
        "snippet": {
            "title": short_title[:100],
            "description": full_desc,
            "categoryId": "22",
        },
        "status": {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(str(mp4_path), mimetype="video/mp4", resumable=True)
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)
    response = None
    while response is None:
        _, response = request.next_chunk()
    return response["id"]


def main() -> None:
    raw_sources = os.environ.get("SOURCE_FEEDS_JSON", "[]").strip()
    sources = json.loads(raw_sources)
    processed = load_processed()
    processed_set = set(processed)
    privacy = os.environ.get("YT_PRIVACY_STATUS", "private").strip() or "private"

    for item in sources:
        vid_id = item["id"]
        if vid_id in processed_set:
            continue

        src_file = download_source(item["url"], WORK_DIR / f"{vid_id}.mp4")
        transcript = transcribe(src_file)
        if not transcript:
            continue

        clip = pick_clip(transcript, item.get("title", vid_id))
        start, end = float(clip["start"]), float(clip["end"])
        if end <= start:
            continue

        ass_path = WORK_DIR / f"{vid_id}.ass"
        out_mp4 = WORK_DIR / f"{vid_id}_short.mp4"
        build_ass(transcript, start, end, ass_path)
        render_short(src_file, ass_path, out_mp4, start, end)

        yt_id = upload_to_youtube(
            out_mp4,
            clip["title"],
            clip["description"],
            item.get("attribution", ""),
            privacy=privacy,
        )
        print(f"Uploaded Short ID: {yt_id} from source {vid_id}")

        processed.append(vid_id)
        save_processed(processed)
        break


if __name__ == "__main__":
    main()
