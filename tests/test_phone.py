"""Phone lines through Asterisk ARI, against a fake Asterisk (ARI over HTTP and WebSocket, plus RTP)."""

import asyncio
import base64
import importlib
import socket
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

aiohttp = pytest.importorskip("aiohttp")
from aiohttp import web  # noqa: E402

PLUGIN = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PLUGIN.parent))
P = importlib.import_module(f"{PLUGIN.name}.protocol")
server_mod = importlib.import_module(f"{PLUGIN.name}.server")
phone = importlib.import_module(f"{PLUGIN.name}.phone")


def loud_vad(frame):
    return 1.0 if float(np.abs(frame).mean()) > 0.1 else 0.0


# ── pieces ───────────────────────────────────────────────────────────────────

def test_parse_rtp_handles_csrc_extension_and_padding():
    payload = b"\x00\x01\x00\x02"
    plain = struct.pack("!BBHII", 0x80, 118, 1, 2, 3) + payload
    assert phone.parse_rtp(plain) == (118, payload)
    csrc = struct.pack("!BBHII", 0x81, 118, 1, 2, 3) + b"\0" * 4 + payload
    assert phone.parse_rtp(csrc) == (118, payload)
    ext = struct.pack("!BBHII", 0x90, 118, 1, 2, 3) + struct.pack("!HH", 0xBEDE, 1) + b"\0" * 4 + payload
    assert phone.parse_rtp(ext) == (118, payload)
    padded = struct.pack("!BBHII", 0xA0, 118, 1, 2, 3) + payload + b"\0\0\3"
    assert phone.parse_rtp(padded) == (118, payload)
    assert phone.parse_rtp(b"\x00" * 20) is None and phone.parse_rtp(b"\x80") is None


def test_ulaw_round_trip():
    x = np.array([0, 1, -1, 100, -100, 1000, -1000, 8000, -8000, 32767, -32768], np.int16)
    y = phone.ulaw_decode(phone.ulaw_encode(x))
    assert np.all(np.abs(y.astype(int) - x) <= np.maximum(8, np.abs(x.astype(int)) // 16))
    assert phone.ulaw_encode(np.array([0], np.int16)) == b"\xff"  # G.711 silence


def _tone(hz, rate, seconds=0.5, level=8000):
    t = np.arange(int(rate * seconds)) / rate
    return (level * np.sin(2 * np.pi * hz * t)).astype(np.int16)


def _level(x):
    x = x[len(x) // 4:].astype(float)  # past the filter's start-up
    return np.sqrt((x ** 2).mean()) * np.sqrt(2)


def test_halfband_keeps_speech_and_drops_images():
    up = phone.Halfband(up=True)
    out = np.concatenate([up.process(c) for c in np.split(_tone(440, 8000), 20)])  # in chunks
    assert len(out) == 8000
    assert abs(_level(out) - 8000) < 400
    spectrum = np.abs(np.fft.rfft(out[2000:].astype(float)))
    freqs = np.fft.rfftfreq(len(out) - 2000, 1 / 16000)
    assert spectrum[freqs > 4000].max() < spectrum.max() / 300  # no image at 7.56 kHz
    down = phone.Halfband(up=False)
    kept = np.concatenate([down.process(c) for c in np.split(_tone(1000, 16000), 25)])
    assert len(kept) == 4000 and abs(_level(kept) - 8000) < 400
    aliased = phone.Halfband(up=False).process(_tone(6000, 16000))
    assert _level(aliased) < 200  # would fold to 2 kHz without the filter


def test_settings():
    s = phone.settings_from_extra({"phone": {
        "enabled": True, "ari": {"url": "127.0.0.1:8088", "user": "u"},
        "lines": {"hall": {"number": 100, "name": "Hall phone"}, "spare": 101, "broken": {}},
        "transfer_to": "outside,dial"}},
        lambda name: "pw" if name == "SUPERNOVA_PHONE_ARI_PASSWORD" else "")
    assert s.enabled and s.ari_url == "http://127.0.0.1:8088" and s.ari_user == "u" and s.ari_password == "pw"
    assert s.lines == (phone.Line("hall", "100", "Hall phone"), phone.Line("spare", "101", "spare"))
    assert s.transfer_to == ("outside", "dial", 1)
    assert not phone.settings_from_extra({}).enabled
    assert phone.settings_from_extra({"phone": True}).enabled


# ── a fake Asterisk ──────────────────────────────────────────────────────────

class FakeAsterisk:
    def __init__(self):
        self.requests = []  # (method, path, params)
        self.ws = None
        self.ws_ready = asyncio.Event()
        self.auth_ok = False
        self.rtp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.rtp.bind(("127.0.0.1", 0))
        self.rtp.setblocking(False)
        self.our_rtp = None  # where the plugin listens (externalMedia's external_host)
        self.runner = None
        self.url = ""
        self.delete_delay = 0.0  # a slow Asterisk

    async def start(self):
        app = web.Application()
        app.router.add_get("/ari/events", self._events)
        app.router.add_route("*", "/ari/{tail:.*}", self._rest)
        self.runner = web.AppRunner(app)
        await self.runner.setup()
        site = web.TCPSite(self.runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"

    async def stop(self):
        if self.ws is not None:
            await self.ws.close()
        await self.runner.cleanup()
        self.rtp.close()

    async def _events(self, request):
        header = request.headers.get("Authorization", "")
        self.auth_ok = header == "Basic " + base64.b64encode(b"supernova:secret").decode()
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self.ws = ws
        self.ws_ready.set()
        async for _ in ws:
            pass
        return ws

    async def _rest(self, request):
        path = "/" + request.match_info["tail"]
        params = dict(request.query)
        if request.method == "DELETE" and self.delete_delay:
            await asyncio.sleep(self.delete_delay)
        self.requests.append((request.method, path, params))
        if path == "/channels/externalMedia":
            host, port = params["external_host"].split(":")
            self.our_rtp = (host, int(port))
            assert params["format"] == "ulaw"
            return web.json_response({"id": "media-1", "name": "UnicastRTP/127.0.0.1:1-1", "channelvars": {
                "UNICASTRTP_LOCAL_ADDRESS": "127.0.0.1",
                "UNICASTRTP_LOCAL_PORT": str(self.rtp.getsockname()[1])}})
        if path == "/bridges":
            return web.json_response({"id": "bridge-1"})
        if request.method == "POST" and path == "/channels":
            return web.json_response({"id": params.get("channelId", "x")})
        return web.Response(status=204)

    async def event(self, **event):
        await self.ws.send_json(event)

    def calls(self, method, path):
        return [p for m, pth, p in self.requests if m == method and pth == path]

    def take_rtp(self):
        """(payload type, mu-law payload) of each RTP packet we've been sent so far."""
        out = []
        while True:
            try:
                data = self.rtp.recv(4096)
            except BlockingIOError:
                return out
            out.append(phone.parse_rtp(data))

    def say(self, level, ms):
        """Send ``ms`` of audio at ``level`` to the plugin, as 20 ms mu-law RTP packets."""
        n = 160
        payload = phone.ulaw_encode(np.full(n, level * 32767, np.float32).astype(np.int16))
        for i in range(ms // 20):
            packet = struct.pack("!BBHII", 0x80, 0, i, i * n, 99) + payload
            self.rtp.sendto(packet, self.our_rtp)


class Hooks:
    def __init__(self, reply_s=0.1):
        self.server = None
        self.spoken = []
        self.utterances = []
        self.turn_counts = []
        self.interrupts = 0
        self.reply_s = reply_s
        self.opened = []  # (endpoint, what had been spoken by then)

    def on_session_opened(self, ep):
        self.opened.append((ep.endpoint_id, list(self.spoken)))

    async def synthesize(self, text):
        self.spoken.append(text)
        samples = int(16000 * (self.reply_s if text == "A reply." else 0.1))
        return b"\x01\x00" * samples

    async def transcribe(self, audio):
        return f"heard {len(audio)}"

    async def on_utterance(self, ep, text, token):
        self.utterances.append(text)
        self.turn_counts.append(ep.turn_count)
        await self.server.speak(ep, "A reply.")
        await self.server.turn_finished(ep, token)

    async def on_interrupt(self, ep):
        self.interrupts += 1

    async def on_registry_change(self, ep, online):
        pass


async def until(cond, timeout=3.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not cond():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("timed out")
        await asyncio.sleep(0.01)


async def _setup(reply_s=0.1, **phone_settings):
    ast = FakeAsterisk()
    await ast.start()
    hooks = Hooks(reply_s)
    srv = server_mod.IntercomServer(
        hooks, server_mod.ServerSettings(slow_notice_s=0, idle_timeout_s=0, barge_min_s=0.2),
        vad_factory=lambda: loud_vad)
    hooks.server = srv
    settings = phone.PhoneSettings(enabled=True, ari_url=ast.url, ari_password="secret", silence_s=0.3,
                                   lines=(phone.Line("hall", "100", "Hall phone"),), **phone_settings)
    gw = phone.PhoneGateway(srv, settings)
    await gw.start()
    await asyncio.wait_for(gw.connected.wait(), 3)
    await ast.ws_ready.wait()
    return ast, hooks, srv, gw


async def _teardown(ast, srv, gw):
    await gw.stop()
    await srv.stop()
    await ast.stop()


async def _incoming(ast, number="100", channel="chan-1"):
    await ast.event(type="StasisStart", args=[], channel={"id": channel, "name": f"PJSIP/{number}-00000001",
                                                          "caller": {"number": number}})


def test_line_registers_while_asterisk_is_connected():
    async def run():
        ast, hooks, srv, gw = await _setup()
        ep = srv.get("hall")
        assert ep is not None and ep.kind == "phone" and ep.name == "Hall phone"
        assert ep.barge is not None  # talking over a reply interrupts it
        assert ast.auth_ok
        await _teardown(ast, srv, gw)
        assert srv.get("hall") is None
    asyncio.run(run())


def test_incoming_call_greets_listens_and_replies():
    async def run():
        ast, hooks, srv, gw = await _setup()
        await _incoming(ast)
        await until(lambda: ast.calls("POST", "/channels/chan-1/answer"))
        media = ast.calls("POST", "/channels/externalMedia")[0]
        assert media["format"] == "ulaw" and media["direction"] == "both"
        assert ast.calls("POST", "/bridges/bridge-1/addChannel")[0]["channel"] == "chan-1,media-1"
        assert hooks.spoken == ["Hello."]
        await until(lambda: gw.lines["hall"].want_mic is False and srv.get("hall").listening)
        greeting = ast.take_rtp()
        assert len(greeting) == 5  # 100 ms of speech: five 20 ms packets
        assert all(pt == 0 and len(payload) == 160 for pt, payload in greeting)
        ast.say(0.5, 500)
        ast.say(0.0, 600)
        await until(lambda: hooks.utterances)
        await until(lambda: hooks.spoken == ["Hello.", "A reply."])
        await until(lambda: srv.get("hall").listening)  # the reply played; listening again
        await _teardown(ast, srv, gw)
    asyncio.run(run())


def test_agent_hang_up_waits_for_the_goodbye_then_ends_the_call():
    async def run():
        ast, hooks, srv, gw = await _setup()
        await _incoming(ast)
        await until(lambda: srv.get("hall").listening)
        ep = srv.get("hall")
        await srv.speak(ep, "Goodbye.")
        await srv.close_session(ep)
        assert not ast.calls("DELETE", "/channels/chan-1")  # the goodbye is still playing
        await until(lambda: ast.calls("DELETE", "/channels/chan-1"))
        assert ast.calls("DELETE", "/bridges/bridge-1") and ast.calls("DELETE", "/channels/media-1")
        assert gw.lines["hall"].call is None
        await _teardown(ast, srv, gw)
    asyncio.run(run())


def test_caller_hanging_up_ends_the_conversation():
    async def run():
        ast, hooks, srv, gw = await _setup()
        await _incoming(ast)
        await until(lambda: srv.get("hall").listening)
        await ast.event(type="StasisEnd", channel={"id": "chan-1"})
        await until(lambda: not srv.get("hall").session_active)
        assert gw.lines["hall"].call is None
        assert ast.calls("DELETE", "/bridges/bridge-1")
        assert not ast.calls("DELETE", "/channels/chan-1")  # it's already gone
        await _teardown(ast, srv, gw)
    asyncio.run(run())


def test_unknown_number_is_turned_away_unless_allowed():
    async def run():
        ast, hooks, srv, gw = await _setup()
        await _incoming(ast, number="555", channel="stranger")
        await until(lambda: ast.calls("DELETE", "/channels/stranger"))
        assert not ast.calls("POST", "/channels/externalMedia")
        await _teardown(ast, srv, gw)

        ast, hooks, srv, gw = await _setup(answer_unknown=True)
        await _incoming(ast, number="555", channel="stranger")
        await until(lambda: ast.calls("POST", "/channels/stranger/answer"))
        await _teardown(ast, srv, gw)
    asyncio.run(run())


def test_second_call_gets_busy():
    async def run():
        ast, hooks, srv, gw = await _setup()
        await _incoming(ast)
        await until(lambda: srv.get("hall").listening)
        await _incoming(ast, channel="chan-2")
        await until(lambda: ast.calls("DELETE", "/channels/chan-2"))
        assert ast.calls("DELETE", "/channels/chan-2")[0]["reason"] == "busy"
        await _teardown(ast, srv, gw)
    asyncio.run(run())


def test_announcement_rings_the_line_and_speaks_when_answered():
    async def run():
        ast, hooks, srv, gw = await _setup()
        assert srv.announce("hall", "Dinner is ready.")
        await until(lambda: ast.calls("POST", "/channels"))
        dial = ast.calls("POST", "/channels")[0]
        assert dial["endpoint"] == "PJSIP/100" and dial["appArgs"] == phone.OUTBOUND_ARG
        await ast.event(type="StasisStart", args=[phone.OUTBOUND_ARG],
                        channel={"id": dial["channelId"], "name": "PJSIP/100-00000002", "caller": {}})
        await until(lambda: "Dinner is ready." in hooks.spoken)
        assert not ast.calls("POST", f"/channels/{dial['channelId']}/answer")  # it was us calling
        assert srv.get("hall").announcement == "Dinner is ready."
        await _teardown(ast, srv, gw)
    asyncio.run(run())


def test_unanswered_announcement_frees_the_line():
    async def run():
        ast, hooks, srv, gw = await _setup()
        srv.announce("hall", "First.")
        srv.announce("hall", "Second.")  # the line isn't in a session: both go out as CALLs
        await until(lambda: ast.calls("POST", "/channels"))
        first = ast.calls("POST", "/channels")[0]["channelId"]
        await ast.event(type="ChannelDestroyed", cause_txt="No answer", channel={"id": first})
        await until(lambda: len(ast.calls("POST", "/channels")) == 2)  # then the next one rings
        await _teardown(ast, srv, gw)
    asyncio.run(run())


def test_transfer_digit_hands_the_call_to_the_dialplan():
    async def run():
        ast, hooks, srv, gw = await _setup()
        await _incoming(ast)
        await until(lambda: srv.get("hall").listening)
        await ast.event(type="ChannelDtmfReceived", digit="0", channel={"id": "chan-1"})
        await until(lambda: ast.calls("POST", "/channels/chan-1/continue"))
        assert ast.calls("POST", "/channels/chan-1/continue")[0] == {
            "context": "internal", "extension": "transfer", "priority": "1"}
        assert not ast.calls("DELETE", "/channels/chan-1")
        assert not srv.get("hall").session_active
        await _teardown(ast, srv, gw)
    asyncio.run(run())


def test_talking_over_a_reply_stops_it():
    async def run():
        ast, hooks, srv, gw = await _setup(reply_s=3.0)
        await _incoming(ast)
        await until(lambda: srv.get("hall").listening)
        ast.take_rtp()
        ast.say(0.5, 400)
        ast.say(0.0, 600)
        await until(lambda: "A reply." in hooks.spoken)
        await asyncio.sleep(0.3)  # the reply is playing
        assert ast.take_rtp()
        ast.say(0.5, 400)  # talk over it
        await until(lambda: not gw.lines["hall"].out)
        await asyncio.sleep(0.1)
        ast.take_rtp()
        await asyncio.sleep(0.2)
        assert not ast.take_rtp()  # silence: the rest of the reply was dropped
        assert hooks.interrupts == 1
        ast.say(0.0, 600)  # and what they said is the next turn
        await until(lambda: len(hooks.utterances) == 2)
        assert hooks.turn_counts == [1, 2]  # only the first message carries the line's tag
        await _teardown(ast, srv, gw)
    asyncio.run(run())


def test_asterisk_going_away_unregisters_the_line():
    async def run():
        ast, hooks, srv, gw = await _setup()
        await ast.ws.close()
        await until(lambda: srv.get("hall") is None)
        await _teardown(ast, srv, gw)
    asyncio.run(run())


def test_stopping_during_a_hang_up_still_releases_the_call_audio():
    async def run():
        ast, hooks, srv, gw = await _setup()
        await _incoming(ast)
        await until(lambda: srv.get("hall").listening)
        ast.delete_delay = 0.2
        call = gw.lines["hall"].call
        await ast.event(type="StasisEnd", channel={"id": "chan-1"})
        await until(lambda: call.ended)  # the hang-up is being handled...
        await gw.stop()  # ...when the gateway shuts down
        assert ast.calls("DELETE", "/bridges/bridge-1") and ast.calls("DELETE", "/channels/media-1")
        await srv.stop()
        await ast.stop()
    asyncio.run(run())


def test_speech_gain_quietens_without_wrapping():
    loud = np.array([32767, -32768, 1000, 0], np.int16)
    quiet = phone.apply_gain(loud, -9.0)
    assert quiet.dtype == np.int16
    assert abs(int(quiet[0]) - round(32767 * 10 ** (-9 / 20))) <= 1 and quiet[1] < 0 and quiet[3] == 0
    assert phone.apply_gain(loud, 0.0) is loud
    assert phone.apply_gain(np.array([30000], np.int16), 6.0)[0] == 32767  # clipped, not wrapped


def test_speech_gain_setting():
    assert phone.settings_from_extra({"phone": {"enabled": True}}).speech_gain_db == -9.0
    assert phone.settings_from_extra({"phone": {"speech_gain_db": -3}}).speech_gain_db == -3.0


def test_answering_a_call_asks_for_the_prompt_start_before_the_greeting():
    async def run():
        ast, hooks, srv, gw = await _setup()
        await _incoming(ast)
        await until(lambda: hooks.spoken)
        assert hooks.opened == [("hall", [])]  # so the slot loads while the greeting plays
        await _teardown(ast, srv, gw)
    asyncio.run(run())
