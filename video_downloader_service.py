"""Local Docker service for downloading public clips."""
from __future__ import annotations

import os
import shutil
import signal
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from video_download import DOWNLOAD_TIMEOUT, MAX_VIDEO_BYTES, public_video_url

DOWNLOAD_SLOTS = threading.BoundedSemaphore(1)


def download_video(url: str, directory: Path) -> Path | None:
    command = [
        'yt-dlp', '--ignore-config', '--no-playlist', '--playlist-items', '1',
        '--match-filter', '!is_live & duration <=? 900', '--max-filesize', str(MAX_VIDEO_BYTES),
        '--use-extractors', 'youtube.*,tiktok.*,instagram.*',
        '--socket-timeout', '12', '--retries', '1', '--fragment-retries', '1',
        '--format', ('bv[height<=720][vcodec^=avc1][ext=mp4]+ba[ext=m4a]/'
                     'b[height<=720][ext=mp4]/b[height<=720]'),
        '--merge-output-format', 'mp4', '--remux-video', 'mp4',
        '--output', str(directory / 'video.%(ext)s'), '--', url,
    ]
    with subprocess.Popen(command, start_new_session=True, stdin=subprocess.DEVNULL,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) as process:
        try:
            exit_code = process.wait(timeout=DOWNLOAD_TIMEOUT)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise
    video = directory / 'video.mp4'
    if exit_code == 0 and video.is_file() and 0 < video.stat().st_size <= MAX_VIDEO_BYTES:
        return video
    return None


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def do_GET(self):
        if self.path != '/health':
            self.send_error(404)
            return
        self.send_response(204)
        self.end_headers()

    def do_POST(self):
        if self.path != '/download':
            self.send_error(404)
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            url = public_video_url(self.rfile.read(length).decode()) if 0 < length <= 2048 else None
        except (ValueError, OSError):
            url = None
        if not url:
            self.send_error(400)
            return
        if not DOWNLOAD_SLOTS.acquire(blocking=False):
            self.send_error(429)
            return
        try:
            with tempfile.TemporaryDirectory() as directory:
                try:
                    video = download_video(url, Path(directory))
                except subprocess.TimeoutExpired:
                    self.send_error(504)
                    return
                if video is None:
                    self.send_error(422)
                    return
                with video.open('rb') as source:
                    self.send_response(200)
                    self.send_header('Content-Type', 'video/mp4')
                    self.send_header('Content-Length', str(video.stat().st_size))
                    self.end_headers()
                    shutil.copyfileobj(source, self.wfile)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        finally:
            DOWNLOAD_SLOTS.release()


if __name__ == '__main__':
    with ThreadingHTTPServer(('0.0.0.0', 8080), Handler) as server:
        server.serve_forever()
