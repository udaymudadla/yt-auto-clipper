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


def load_processed() -> list[str]:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return []


def save_processed(items: list[str]) -> None:
    STATE_FILE.write_text(json.dumps(items, indent=2), encoding="utf-8")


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
    segments, _ = model.transcribe(str(video_path), vad_filter=True)
    return [
        {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()}
        for s in segments
        if s.text.strip()
    ]


def pick_clip(transcript: list[dict], source_title: str) -> dict:
    client = genai.Client(
        api_key=os.environ["GEMINI_API_KEY"].strip(),
        http_options={"api_version": "v1beta"},
    )
    prompt = f"""
Pick ONE high-retention standalone segment (45 to 75 seconds) from this transcript for a YouTube Short.
Start on a strong hook in the first 3 seconds and end on a complete sentence.
Source title: {source_title}

Return ONLY valid JSON matching this schema:
{{"start": 10.0, "end": 68.5, "title": "Punchy Short Title", "description": "2-sentence summary"}}

Transcript:
{json.dumps(transcript)}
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


def build_srt(transcript: list[dict], start: float, end: float, srt_path: Path) -> None:
    def fmt(sec: float) -> str:
        sec = max(0.0, sec)
        ms = int((sec - int(sec)) * 1000)
        s = int(sec) % 60
        m = (int(sec) // 60) % 60
        h = int(sec) // 3600
        return f"{h:02}:{m:02}:{s:02},{ms:03}"

    blocks = []
    n = 1
    for seg in transcript:
        if seg["end"] <= start or seg["start"] >= end:
            continue
        r_start = max(0.0, seg["start"] - start)
        r_end = min(end - start, seg["end"] - start)
        if r_end <= r_start:
            continue
        blocks.append(f"{n}\n{fmt(r_start)} --> {fmt(r_end)}\n{seg['text']}\n")
        n += 1
    srt_path.write_text("\n".join(blocks), encoding="utf-8")


def render_short(src_video: Path, srt_path: Path, out_mp4: Path, start: float, end: float) -> None:
    duration = round(end - start, 2)
    vf = (
        f"[0:v]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=20:5[bg];"
        f"[0:v]scale=1080:-2:force_original_aspect_ratio=decrease[fg];"
        f"[bg][fg]overlay=(W-w)/2:(H-h)/2,"
        f"subtitles='{srt_path.as_posix()}':force_style='FontSize=20,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,Outline=2,Alignment=2,MarginV=140'[v]"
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
    token_endpoint = "https://" + "[oauth2.googleapis.com/token](https://oauth2.googleapis.com/token)"
    upload_scope = "https://" + "[www.googleapis.com/auth/youtube.upload](https://www.googleapis.com/auth/youtube.upload)"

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

        srt_path = WORK_DIR / f"{vid_id}.srt"
        out_mp4 = WORK_DIR / f"{vid_id}_short.mp4"
        build_srt(transcript, start, end, srt_path)
        render_short(src_file, srt_path, out_mp4, start, end)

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
