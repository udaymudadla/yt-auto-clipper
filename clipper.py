import json
import os
import re
import subprocess
import requests
from pathlib import Path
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
    gh_token = os.environ.get("GITHUB_TOKEN")

    match = re.match(
        r"^https?://github\.com/([^/]+)/([^/]+)/releases/download/([^/]+)/(.+)$",
        url,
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

    with requests.get(url, headers=headers, stream=True, allow_redirects=True, timeout=180) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=262144):
                if chunk:
                    f.write(chunk)
    return dest
