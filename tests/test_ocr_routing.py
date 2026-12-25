import asyncio
import unittest
from unittest.mock import AsyncMock, patch

import httpx
import ocr_routing as routing


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.local = "http://localhost:8000/ocrOutput"
        self.remote = "https://ocr.example/ocrOutput"
        self.enterContext(patch.multiple(routing, OCR_SERVER_URL=self.local, OCR_FALLBACK_URL=self.remote))
        self.enterContext(patch.dict("os.environ", OCR_TELEMETRY_URL=""))

    def test_local_first(self):
        send = AsyncMock(return_value="ok")
        self.assertEqual(asyncio.run(routing.request_ocr(send)), (self.local, "ok"))
        send.assert_awaited_once_with(self.local)

    def test_connect_failure(self):
        for telemetry in (False, True):
            send = AsyncMock(side_effect=[httpx.ConnectError("offline"), "ok"])
            url, _ = asyncio.run(routing.request_ocr(send, telemetry=telemetry))
            expected = [self.local, self.remote]
            if telemetry:
                expected = [routing.telemetry_url(u) for u in expected]
            self.assertEqual([c.args[0] for c in send.await_args_list], expected)
            self.assertEqual(url, expected[1])

    def test_no_replay_on_read_timeout(self):
        send = AsyncMock(side_effect=httpx.ReadTimeout("slow"))
        with self.assertRaises(httpx.ReadTimeout):
            asyncio.run(routing.request_ocr(send))
        send.assert_awaited_once_with(self.local)
