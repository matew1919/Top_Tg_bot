import unittest
import urllib.error
import urllib.request
from pathlib import Path
from threading import Thread
from unittest.mock import AsyncMock, Mock, patch
from http.server import ThreadingHTTPServer

import httpx

from bot import handle_message, send_downloaded_video
from video_download import COMMAND, public_video_url
from video_downloader_service import Handler


class VideoUrlTests(unittest.TestCase):
    def test_canonicalizes_supported_links(self):
        links = {
            'https://youtu.be/dQw4w9WgXcQ?si=abc': 'https://www.youtube.com/watch?v=dQw4w9WgXcQ',
            'https://youtube.com/shorts/dQw4w9WgXcQ?feature=share': 'https://www.youtube.com/watch?v=dQw4w9WgXcQ',
            'https://vm.tiktok.com/Zabc123/': 'https://vm.tiktok.com/Zabc123/',
            'https://tiktok.com/@someone/video/123?tracking=x': 'https://www.tiktok.com/@someone/video/123',
            'https://instagram.com/reel/Ab_123/?igsh=abc': 'https://www.instagram.com/reel/Ab_123/',
        }
        for source, expected in links.items():
            with self.subTest(source=source):
                self.assertEqual(public_video_url(source), expected)

    def test_rejects_other_hosts_and_non_video_urls(self):
        for url in ('https://youtube.com.evil.test/watch?v=dQw4w9WgXcQ',
                    'https://youtube.com@localhost/watch?v=dQw4w9WgXcQ',
                    'https://youtube.com/redirect?q=https://elsewhere.test',
                    'https://youtu.be/dQw4w9WgXcQ https://example.com',
                    'https://instagram.com/accounts/login/', 'http://127.0.0.1'):
            self.assertIsNone(public_video_url(url), url)
        self.assertEqual(COMMAND.fullmatch('???').group(1), '')
        self.assertIsNone(COMMAND.fullmatch('обычный вопрос???'))


class ServiceTests(unittest.TestCase):
    def test_download_returns_file_and_rejects_unapproved_urls(self):
        with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            endpoint = f'http://127.0.0.1:{server.server_port}'
            self.addCleanup(thread.join, 2)
            def download(url, directory):
                video = Path(directory) / 'video.mp4'
                video.write_bytes(b'video content')
                return video
            try:
                with patch('video_downloader_service.download_video', side_effect=download) as call:
                    with urllib.request.urlopen(endpoint + '/health', timeout=2) as response:
                        self.assertEqual(response.status, 204)
                    with self.assertRaises(urllib.error.HTTPError) as error:
                        urllib.request.urlopen(endpoint + '/download', b'http://127.0.0.1', timeout=2)
                    self.assertEqual(error.exception.code, 400)
                    error.exception.close()
                    with urllib.request.urlopen(endpoint + '/download',
                                                b'https://youtu.be/dQw4w9WgXcQ', timeout=2) as response:
                        self.assertEqual(response.read(), b'video content')
                    self.assertEqual(call.call_count, 1)
            finally:
                server.shutdown()


class BotTests(unittest.IsolatedAsyncioTestCase):
    async def test_handler_routes_download_before_normal_reply(self):
        message = Mock(text='??? https://youtu.be/dQw4w9WgXcQ', caption=None,
                       from_user=Mock(id=1, is_bot=False), reply_to_message=None)
        context = Mock(application=Mock(bot_data={}))
        def capture(coro, **_kwargs):
            coro.close()
        context.application.create_task.side_effect = capture
        with patch('bot._process_incoming_messages', new_callable=AsyncMock) as regular:
            await handle_message(Mock(message=message), context)
            regular.assert_not_called()
        context.application.create_task.assert_called_once()

    async def test_sends_video_from_replied_link(self):
        message = Mock(reply_to_message=Mock(text='https://youtu.be/dQw4w9WgXcQ'))
        async def send(*, video, **_kwargs):
            self.assertEqual(video.read(), b'video content')
        message.reply_video = AsyncMock(side_effect=send)
        def respond(request):
            self.assertEqual(request.content, b'https://www.youtube.com/watch?v=dQw4w9WgXcQ')
            return httpx.Response(200, content=b'video content', headers={'Content-Type': 'video/mp4'})
        client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        with patch('bot.httpx.AsyncClient', return_value=client):
            await send_downloaded_video(message, '', {})
        message.reply_video.assert_awaited_once()
