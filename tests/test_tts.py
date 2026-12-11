"""Hermetic tests: no Chatterbox server, no network."""

from __future__ import annotations

import json
import struct

import httpx
import pytest

from livekit.agents import APIConnectionError, APIStatusError
from livekit.plugins import chatterbox
from livekit.plugins.chatterbox.tts import parse_wav_header


def wav_header(sample_rate: int = 24000, channels: int = 1, extra_chunk: bool = False) -> bytes:
    fmt = struct.pack(
        "<HHIIHH", 1, channels, sample_rate, sample_rate * channels * 2, channels * 2, 16
    )
    body = b"fmt " + struct.pack("<I", len(fmt)) + fmt
    if extra_chunk:
        body += b"LIST" + struct.pack("<I", 4) + b"INFO"
    # streamed WAVs don't know their length, so servers write 0 or 0xFFFFFFFF
    return (
        b"RIFF"
        + struct.pack("<I", 0xFFFFFFFF)
        + b"WAVE"
        + body
        + b"data"
        + struct.pack("<I", 0xFFFFFFFF)
    )


def test_header_needs_more_bytes() -> None:
    full = wav_header()
    for n in (0, 11, 20, len(full) - 1):
        assert parse_wav_header(full[:n]) is None


def test_header_parses_rate_channels_and_trailing_pcm() -> None:
    assert parse_wav_header(wav_header(22050, 2) + b"\x01\x02") == (22050, 2, b"\x01\x02")


def test_header_skips_unknown_chunks() -> None:
    assert parse_wav_header(wav_header(extra_chunk=True)) == (24000, 1, b"")


def test_header_rejects_non_wav() -> None:
    with pytest.raises(APIConnectionError):
        parse_wav_header(b"ID3\x04" + b"\x00" * 20)


def make_tts(handler: httpx.MockTransport, **kwargs: object) -> chatterbox.TTS:
    client = httpx.AsyncClient(transport=handler)
    return chatterbox.TTS(http_client=client, **kwargs)  # type: ignore[arg-type]


class Recorder:
    """Mock server that streams the given byte chunks and records the request."""

    def __init__(self, chunks: list[bytes], status: int = 200) -> None:
        self.chunks, self.status, self.requests = chunks, status, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(self.status, stream=httpx.ByteStream(b"".join(self.chunks)))


class ChunkedRecorder(Recorder):
    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)

        class S(httpx.AsyncByteStream):
            async def __aiter__(inner):  # noqa: N805
                for c in self.chunks:
                    yield c

        return httpx.Response(self.status, stream=S())


async def collect(t: chatterbox.TTS, text: str = "Hello there.") -> list:
    return [ev.frame async for ev in t.synthesize(text)]


async def test_streams_pcm_split_across_odd_chunk_boundaries() -> None:
    pcm = struct.pack("<4800h", *range(4800))  # 0.2 s at 24 kHz
    stream = wav_header() + pcm
    # split the header itself and leave odd byte counts in every chunk
    chunks = [stream[:7], stream[7:31], stream[31:101], stream[101:2001], stream[2001:]]
    server = ChunkedRecorder(chunks)
    t = make_tts(httpx.MockTransport(server))

    frames = await collect(t)

    got = b"".join(bytes(f.data) for f in frames)
    # the framework may append a short run of trailing silence after the last frame
    assert got[: len(pcm)] == pcm
    assert set(got[len(pcm) :]) <= {0}
    assert frames[0].sample_rate == 24000
    await t.aclose()


async def test_request_body_carries_options() -> None:
    server = ChunkedRecorder([wav_header() + b"\x00\x00" * 240])
    t = make_tts(
        httpx.MockTransport(server),
        base_url="http://box:4123/",
        voice="diane",
        exaggeration=0.7,
        chunk_chars=40,
    )
    await collect(t, "Hi.")

    req = server.requests[0]
    assert str(req.url) == "http://box:4123/v1/audio/speech/stream"
    body = json.loads(req.content)
    assert body == {
        "input": "Hi.",
        "voice": "diane",
        "exaggeration": 0.7,
        "streaming_chunk_size": 40,
        "streaming_strategy": "word",
    }


async def test_update_options_applies_to_next_request() -> None:
    server = ChunkedRecorder([wav_header() + b"\x00\x00" * 240])
    t = make_tts(httpx.MockTransport(server), voice="a")
    t.update_options(voice="b", temperature=0.3, chunk_chars=None)
    await collect(t)
    body = json.loads(server.requests[0].content)
    assert body["voice"] == "b"
    assert body["temperature"] == 0.3
    assert "streaming_chunk_size" not in body


async def test_http_error_becomes_status_error() -> None:
    server = ChunkedRecorder([b'{"detail":"voice not found"}'], status=404)
    t = make_tts(httpx.MockTransport(server))
    with pytest.raises(APIStatusError) as info:
        async for _ in t.synthesize("Hi.").__aiter__():
            pass
    assert info.value.status_code == 404
