"""URL rules shared by the Telegram bot and its video downloader."""
from __future__ import annotations

import re
from urllib.parse import parse_qs, urlsplit

COMMAND = re.compile(r'^\s*\?\?\?(?=\s|https?://|$)\s*(.*)$', re.IGNORECASE | re.DOTALL)
MAX_VIDEO_BYTES = 49_000_000
DOWNLOAD_TIMEOUT = 150


def public_video_url(raw: str) -> str | None:
    """Accept one public video URL and discard tracking and redirect parameters."""
    if not raw or len(raw) > 2048 or any(c.isspace() or ord(c) < 32 for c in raw):
        return None
    try:
        parts = urlsplit(raw)
    except ValueError:
        return None
    if parts.scheme not in ('http', 'https'):
        return None
    host = parts.netloc.lower()
    path = parts.path.rstrip('/')
    video_id = None
    if host == 'youtu.be':
        video_id = path.removeprefix('/')
    elif host in ('youtube.com', 'www.youtube.com', 'm.youtube.com'):
        if path == '/watch':
            video_id = parse_qs(parts.query).get('v', [''])[0]
        else:
            match = re.fullmatch(r'/(?:shorts|live|embed)/([\w-]+)', path, re.ASCII)
            if match:
                video_id = match[1]
    if video_id and re.fullmatch(r'[A-Za-z0-9_-]{11}', video_id):
        return 'https://www.youtube.com/watch?v=' + video_id
    if host in ('tiktok.com', 'www.tiktok.com', 'm.tiktok.com'):
        if re.fullmatch(r'/@[A-Za-z0-9_.-]+/video/[0-9]+', path):
            return 'https://www.tiktok.com' + path
        if re.fullmatch(r'/t/[A-Za-z0-9]+', path):
            return 'https://www.tiktok.com' + path + '/'
    if host in ('vm.tiktok.com', 'vt.tiktok.com') and re.fullmatch(r'/[A-Za-z0-9]+', path):
        return f'https://{host}{path}/'
    if host in ('instagram.com', 'www.instagram.com') and re.fullmatch(
        r'/(?:reel|reels|p|tv)/[A-Za-z0-9_-]+', path
    ):
        return 'https://www.instagram.com' + path.replace('/reels/', '/reel/', 1) + '/'
    return None
