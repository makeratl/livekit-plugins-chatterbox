"""Synthesize one line against a running server and report first-audio latency.

Usage: python examples/say.py "Some text" [voice] [base_url]
"""

from __future__ import annotations

import asyncio
import sys
import time

from livekit.plugins import chatterbox


async def main() -> None:
    text = sys.argv[1] if len(sys.argv) > 1 else "Hello from Chatterbox."
    voice = sys.argv[2] if len(sys.argv) > 2 else None
    base_url = sys.argv[3] if len(sys.argv) > 3 else chatterbox.tts.DEFAULT_BASE_URL

    tts = chatterbox.TTS(base_url=base_url, voice=voice)
    start = time.perf_counter()
    first: float | None = None
    samples, rate = 0, 0
    async for ev in tts.synthesize(text):
        if first is None:
            first = time.perf_counter() - start
        samples += ev.frame.samples_per_channel
        rate = ev.frame.sample_rate
    total = time.perf_counter() - start
    await tts.aclose()
    print(
        f"first audio {first * 1000:.0f} ms, total {total * 1000:.0f} ms, "
        f"{samples / rate:.2f} s of audio at {rate} Hz"
    )


if __name__ == "__main__":
    asyncio.run(main())
