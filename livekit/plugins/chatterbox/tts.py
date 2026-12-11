# Copyright 2026 Steven Burns
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Chatterbox TTS for LiveKit Agents, talking to a self-hosted Chatterbox TTS API server.

The server's `POST /v1/audio/speech/stream` endpoint answers with one WAV header
followed by raw 16-bit PCM, one block per text chunk it synthesizes. The plugin
parses the header once, then pushes the PCM straight to the audio emitter, so the
first block reaches the room as soon as the GPU produces it.

This is a non-streaming TTS (`ChunkedStream`). `AgentSession` wraps it in
`tts.StreamAdapter`, which splits the LLM's token stream into sentences and
synthesizes them one at a time: the right shape for a sentence-level model.
"""

from __future__ import annotations

import struct
import uuid
from dataclasses import dataclass, replace

import httpx

from livekit.agents import (
    APIConnectionError,
    APIConnectOptions,
    APIStatusError,
    APITimeoutError,
    tts,
)
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, NOT_GIVEN, NotGivenOr
from livekit.agents.utils import is_given

DEFAULT_BASE_URL = "http://localhost:4123"
DEFAULT_SAMPLE_RATE = 24000
"""Chatterbox's native rate. Each response's WAV header sets the real rate; this
value is only what the plugin advertises before the first request."""


@dataclass
class _TTSOptions:
    base_url: str
    voice: str | None
    exaggeration: float | None
    cfg_weight: float | None
    temperature: float | None
    chunk_chars: int | None


class TTS(tts.TTS):
    """Text-to-speech through a self-hosted Chatterbox TTS API server."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        voice: str | None = None,
        exaggeration: float | None = None,
        cfg_weight: float | None = None,
        temperature: float | None = None,
        chunk_chars: int | None = 50,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        """Create a Chatterbox TTS.

        Args:
            base_url: Root URL of the Chatterbox TTS API server.
            voice: Name of a voice in the server's voice library. `None` uses the
                server's default voice.
            exaggeration: Emotion intensity. `None` uses the server default.
            cfg_weight: Pace and guidance weight. `None` uses the server default.
            temperature: Sampling temperature. `None` uses the server default.
            chunk_chars: Target characters per synthesis chunk, split on word
                boundaries. Chatterbox generates each chunk whole before sending it,
                so smaller chunks mean earlier first audio. `None` sends the server's
                own chunking settings.
            sample_rate: Rate advertised before the first response. The WAV header
                of each response overrides it.
            http_client: An `httpx.AsyncClient` to reuse. The plugin creates one when
                omitted, and only closes a client it created.
        """
        super().__init__(
            capabilities=tts.TTSCapabilities(streaming=False),
            sample_rate=sample_rate,
            num_channels=1,
        )
        self._opts = _TTSOptions(
            base_url=base_url.rstrip("/"),
            voice=voice,
            exaggeration=exaggeration,
            cfg_weight=cfg_weight,
            temperature=temperature,
            chunk_chars=chunk_chars,
        )
        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=5.0))

    @property
    def model(self) -> str:
        """The model name reported in metrics."""
        return "chatterbox"

    @property
    def provider(self) -> str:
        """The provider name reported in metrics."""
        return "chatterbox"

    def update_options(
        self,
        *,
        voice: NotGivenOr[str | None] = NOT_GIVEN,
        exaggeration: NotGivenOr[float | None] = NOT_GIVEN,
        cfg_weight: NotGivenOr[float | None] = NOT_GIVEN,
        temperature: NotGivenOr[float | None] = NOT_GIVEN,
        chunk_chars: NotGivenOr[int | None] = NOT_GIVEN,
    ) -> None:
        """Change synthesis options. The change applies from the next request."""
        if is_given(voice):
            self._opts.voice = voice
        if is_given(exaggeration):
            self._opts.exaggeration = exaggeration
        if is_given(cfg_weight):
            self._opts.cfg_weight = cfg_weight
        if is_given(temperature):
            self._opts.temperature = temperature
        if is_given(chunk_chars):
            self._opts.chunk_chars = chunk_chars

    def synthesize(
        self, text: str, *, conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS
    ) -> ChunkedStream:
        """Synthesize one piece of text."""
        return ChunkedStream(tts=self, input_text=text, conn_options=conn_options)

    async def aclose(self) -> None:
        """Close the HTTP client if the plugin created it."""
        if self._owns_client:
            await self._client.aclose()


class ChunkedStream(tts.ChunkedStream):
    """One synthesis request to the Chatterbox server."""

    def __init__(self, *, tts: TTS, input_text: str, conn_options: APIConnectOptions) -> None:
        super().__init__(tts=tts, input_text=input_text, conn_options=conn_options)
        self._tts: TTS = tts
        self._opts = replace(tts._opts)

    def _request_body(self) -> dict[str, object]:
        o = self._opts
        body: dict[str, object] = {"input": self.input_text}
        if o.voice:
            body["voice"] = o.voice
        for key in ("exaggeration", "cfg_weight", "temperature"):
            value = getattr(o, key)
            if value is not None:
                body[key] = value
        if o.chunk_chars:
            body["streaming_chunk_size"] = o.chunk_chars
            body["streaming_strategy"] = "word"
        return body

    async def _run(self, output_emitter: tts.AudioEmitter) -> None:
        header = bytearray()
        carry = b""  # keeps PCM samples 2-byte aligned across HTTP chunks
        started = False
        try:
            async with self._tts._client.stream(
                "POST",
                f"{self._opts.base_url}/v1/audio/speech/stream",
                json=self._request_body(),
                timeout=httpx.Timeout(60.0, connect=self._conn_options.timeout),
            ) as resp:
                if resp.status_code != 200:
                    detail = (await resp.aread())[:300].decode(errors="replace")
                    raise APIStatusError(
                        "Chatterbox request failed",
                        status_code=resp.status_code,
                        body=detail,
                    )

                async for chunk in resp.aiter_bytes():
                    if not started:
                        header += chunk
                        parsed = parse_wav_header(bytes(header))
                        if parsed is None:
                            continue  # header not complete yet
                        sample_rate, channels, chunk = parsed
                        output_emitter.initialize(
                            request_id=str(uuid.uuid4()),
                            sample_rate=sample_rate,
                            num_channels=channels,
                            mime_type="audio/pcm",
                        )
                        started = True
                    data = carry + chunk
                    cut = len(data) - (len(data) % 2)
                    if cut:
                        output_emitter.push(data[:cut])
                    carry = data[cut:]

            if not started:
                raise APIConnectionError("Chatterbox returned no audio")
            output_emitter.flush()
        except httpx.TimeoutException as e:
            raise APITimeoutError() from e
        except httpx.HTTPError as e:
            raise APIConnectionError("failed to reach the Chatterbox server") from e


def parse_wav_header(buf: bytes) -> tuple[int, int, bytes] | None:
    """Parse a streamed WAV header.

    Returns `(sample_rate, channels, pcm_after_header)` once the header is complete,
    or `None` while more bytes are needed.

    Raises:
        APIConnectionError: The stream is not a WAV stream.
    """
    if len(buf) < 12:
        return None
    if buf[:4] != b"RIFF" or buf[8:12] != b"WAVE":
        raise APIConnectionError("Chatterbox stream did not start with a WAV header")
    pos, sample_rate, channels = 12, None, None
    while pos + 8 <= len(buf):
        chunk_id = buf[pos : pos + 4]
        size = struct.unpack("<I", buf[pos + 4 : pos + 8])[0]
        if chunk_id == b"fmt ":
            if pos + 8 + 16 > len(buf):
                return None
            channels, sample_rate = struct.unpack("<HI", buf[pos + 10 : pos + 16])
            pos += 8 + size
        elif chunk_id == b"data":
            if sample_rate is None or channels is None:
                raise APIConnectionError("WAV data chunk came before the fmt chunk")
            return sample_rate, channels, buf[pos + 8 :]
        else:
            pos += 8 + size
    return None
