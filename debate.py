#!/usr/bin/env python3
"""Sports debate assistant: mic → Deepgram STT → Claude claim detection → StatMuse stats."""

import asyncio
import json
import os
import time
from collections import deque

import anthropic
from deepgram import DeepgramClient, LiveTranscriptionEvents, LiveOptions, Microphone
from dotenv import load_dotenv

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
DEEPGRAM_API_KEY = os.environ["DEEPGRAM_API_KEY"]
ANTHROPIC_API_KEY = os.environ["ANTHROPIC_API_KEY"]

# Model note: claude-sonnet-4-20250514 (Sonnet 4.0) retires 2026-06-15.
# Upgrade path: replace with "claude-sonnet-4-6" before that date.
MODEL = "claude-sonnet-4-20250514"

BUFFER_WINDOW = 30       # seconds of speech to keep in rolling transcript
CLAUDE_INTERVAL = 10     # seconds between analysis calls
MIN_WORDS = 6            # skip Claude if fewer words were spoken

# ── Shared state ──────────────────────────────────────────────────────────────
# deque holds (timestamp, sentence) pairs; pruned to BUFFER_WINDOW seconds.
# Appended by the Deepgram callback thread; read by the asyncio loop — safe
# because Python's GIL protects individual deque.append / popleft calls.
transcript_buffer: deque[tuple[float, str]] = deque()
_analyzing = False          # prevents overlapping Claude calls
last_topic: str | None = None

# ── Claude client ─────────────────────────────────────────────────────────────
claude = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

# Large stable system prompt — cached on first call, read from cache thereafter.
# cache_control: ephemeral gives a 5-minute TTL; re-cached automatically if it
# lapses.  Verify hits via usage.cache_read_input_tokens printed at runtime.
SYSTEM_PROMPT = """\
You are a sports statistics assistant.  Your only job is to parse raw speech
transcripts and decide whether a clear, debatable sports claim was made that
can be fact-checked with statistics.

RESPOND WITH VALID JSON ONLY — no preamble, no explanation, nothing else:
{
  "has_claim": <true or false>,
  "query":     <plain-English stats question to look up, or null>,
  "topic":     <short label e.g. "Brady vs Manning Super Bowl rings", or null>,
  "topic_shift": <true if the dominant sports topic changed from the previous topic>,
  "confidence": <"high" | "medium" | "low">
}

SET has_claim=true ONLY when ALL of the following are true:
  1. A SPECIFIC, VERIFIABLE sports claim is made — names, teams, records, seasons, stats.
  2. The claim is DEBATABLE or fact-checkable (e.g. "LeBron passed Kareem",
     "The Warriors won more titles than the Celtics in the 2010s").
  3. The sentence is COMPLETE — not a mid-sentence fragment.
  4. Confidence is "high" or "medium".  Never return has_claim=true with confidence="low".

NEVER set has_claim=true for:
  • Vague opinions without specifics  ("he's incredible", "best team ever")
  • Non-sports topics
  • Filler, greetings, incomplete thoughts, background noise transcriptions
  • Claims already handled this session (same topic, no new angle)

TOPIC SHIFT: Set topic_shift=true when the dominant sports discussion has
meaningfully changed from the previous topic supplied in the user message.

QUERY: Write as a plain-English question suited for a sports stats database.
Examples:
  "How many career touchdown passes does Tom Brady have?"
  "What is LeBron James's all-time points record?"
  "How many NBA championships did the Golden State Warriors win between 2015 and 2022?"
"""


# ── StatMuse integration ───────────────────────────────────────────────────────
def statmuse_stub(query: str) -> str:
    """
    Stub — replace with a real StatMuse call.

    StatMuse exposes a natural-language search at:
        https://www.statmuse.com/nba/ask?q=<url-encoded-query>
    The page returns structured JSON inside a <script id="__NEXT_DATA__"> tag.
    A minimal real implementation:

        import httpx, urllib.parse
        from bs4 import BeautifulSoup

        async def fetch_stats(query: str) -> str:
            url = "https://www.statmuse.com/nba/ask"   # swap sport as needed
            async with httpx.AsyncClient(headers={"User-Agent": "Mozilla/5.0"}) as http:
                r = await http.get(url, params={"q": query}, timeout=10)
                soup = BeautifulSoup(r.text, "html.parser")
                tag = soup.find(id="__NEXT_DATA__")
                data = json.loads(tag.string)
                # navigate data["props"]["pageProps"]["visual"]["summary"]["text"]
                return data["props"]["pageProps"]["visual"]["summary"]["text"]
    """
    return f"[STUB] Real stats would appear here for: {query!r}"


async def fetch_stats(query: str) -> str:
    """Async wrapper around the StatMuse call (stub for now)."""
    # When you replace the stub, make this a real async HTTP call.
    return await asyncio.get_event_loop().run_in_executor(
        None, statmuse_stub, query
    )


# ── Transcript helpers ────────────────────────────────────────────────────────
def rolling_transcript() -> str:
    cutoff = time.time() - BUFFER_WINDOW
    return " ".join(text for ts, text in transcript_buffer if ts >= cutoff)


def prune_buffer() -> None:
    cutoff = time.time() - BUFFER_WINDOW
    while transcript_buffer and transcript_buffer[0][0] < cutoff:
        transcript_buffer.popleft()


# ── Claude analysis ───────────────────────────────────────────────────────────
async def analyze(transcript: str) -> None:
    global _analyzing, last_topic

    if _analyzing:
        return
    if len(transcript.split()) < MIN_WORDS:
        return

    _analyzing = True
    try:
        user_msg = (
            f"Previous topic: {last_topic or 'none'}\n\n"
            f"Transcript:\n{transcript}"
        )
        response = claude.messages.create(
            model=MODEL,
            max_tokens=300,
            system=[
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},   # cache the stable prompt
                }
            ],
            messages=[{"role": "user", "content": user_msg}],
        )

        # Surface cache statistics so you can verify the cache is warming up
        u = response.usage
        cache_hit = getattr(u, "cache_read_input_tokens", 0) or 0
        cache_write = getattr(u, "cache_creation_input_tokens", 0) or 0
        if cache_hit:
            print(f"  [cache hit {cache_hit} tok]", end="")
        elif cache_write:
            print(f"  [cache write {cache_write} tok]", end="")

        raw = response.content[0].text.strip()
        result = json.loads(raw)

        if result.get("topic_shift") and result.get("topic"):
            print(f"\n── Topic shift → {result['topic']}")

        has_claim = result.get("has_claim", False)
        confidence = result.get("confidence", "low")

        if has_claim and confidence in ("high", "medium") and result.get("query"):
            query = result["query"]
            topic = result.get("topic") or query
            print(f"\n🏀 Claim ({confidence}) | {topic}")
            print(f"   Looking up: {query}")
            stats = await fetch_stats(query)
            print(f"   {stats}\n")
            last_topic = topic

    except json.JSONDecodeError:
        # Claude occasionally prepends a sentence; ignore silently for now.
        # If this happens often, add a json-extraction fallback here.
        pass
    except anthropic.APIError as exc:
        print(f"\n[Claude error: {exc}]")
    finally:
        _analyzing = False


# ── Main event loop ───────────────────────────────────────────────────────────
async def main() -> None:
    print("Sports Debate Assistant")
    print("=" * 42)
    print(f"Model : {MODEL}")
    print(f"Buffer: {BUFFER_WINDOW}s rolling  |  Claude every {CLAUDE_INTERVAL}s")
    print("Listening… start talking about sports (Ctrl-C to quit)\n")

    deepgram = DeepgramClient(DEEPGRAM_API_KEY)
    conn = deepgram.listen.asyncwebsocket.v("1")

    async def on_transcript(self, result, **kwargs):  # noqa: N803
        sentence: str = result.channel.alternatives[0].transcript
        if sentence and result.is_final:
            transcript_buffer.append((time.time(), sentence))
            print(f"  {sentence}")

    async def on_error(self, error, **kwargs):  # noqa: N803
        print(f"\n[Deepgram error: {error}]")

    conn.on(LiveTranscriptionEvents.Transcript, on_transcript)
    conn.on(LiveTranscriptionEvents.Error, on_error)

    options = LiveOptions(
        model="nova-2",
        language="en-US",
        smart_format=True,
        punctuate=True,
        interim_results=False,
        endpointing=600,    # ms of silence before finalising a sentence
    )

    await conn.start(options)

    mic = Microphone(conn.send)
    mic.start()

    last_call = 0.0
    try:
        while True:
            await asyncio.sleep(1)
            now = time.time()
            prune_buffer()
            if now - last_call >= CLAUDE_INTERVAL:
                last_call = now
                transcript = rolling_transcript()
                asyncio.create_task(analyze(transcript))
    except KeyboardInterrupt:
        print("\n\nShutting down…")
    finally:
        mic.finish()
        await conn.finish()
        print("Done.")


if __name__ == "__main__":
    asyncio.run(main())
