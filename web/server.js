import 'dotenv/config'
import http from 'http'
import express from 'express'
import { WebSocketServer } from 'ws'
import Anthropic from '@anthropic-ai/sdk'
import { createClient, LiveTranscriptionEvents } from '@deepgram/sdk'

const DEEPGRAM_API_KEY = process.env.DEEPGRAM_API_KEY
const ANTHROPIC_API_KEY = process.env.ANTHROPIC_API_KEY
const PORT = Number(process.env.PORT) || 3001

if (!DEEPGRAM_API_KEY || !ANTHROPIC_API_KEY) {
  console.error('Missing DEEPGRAM_API_KEY or ANTHROPIC_API_KEY in environment')
  process.exit(1)
}

const BUFFER_WINDOW = 30    // seconds
const CLAUDE_INTERVAL = 10  // seconds
const MIN_WORDS = 6

const MODEL = 'claude-sonnet-4-6'

const SYSTEM_PROMPT = `You are a sports statistics assistant.  Your only job is to parse raw speech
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
  "How many NBA championships did the Golden State Warriors win between 2015 and 2022?"`

const claude = new Anthropic({ apiKey: ANTHROPIC_API_KEY })
const deepgramClient = createClient(DEEPGRAM_API_KEY)

function statmuseLookup(query) {
  // Stub — replace with real StatMuse HTTP call when ready.
  // Real implementation: GET https://www.statmuse.com/nba/ask?q=<encoded query>
  // Parse <script id="__NEXT_DATA__"> JSON →
  //   data.props.pageProps.visual.summary.text
  return `[STUB] Real stats would appear here for: ${JSON.stringify(query)}`
}

const app = express()
const server = http.createServer(app)
const wss = new WebSocketServer({ server, path: '/ws' })

wss.on('connection', (ws) => {
  console.log('[server] browser connected')

  // Per-connection state
  const transcriptBuffer = []   // [{ts: number, text: string}]
  let analyzing = false
  let lastTopic = null
  let dgConn = null
  let analysisTimer = null

  function rollingTranscript() {
    const cutoff = Date.now() / 1000 - BUFFER_WINDOW
    return transcriptBuffer
      .filter(e => e.ts >= cutoff)
      .map(e => e.text)
      .join(' ')
  }

  function pruneBuffer() {
    const cutoff = Date.now() / 1000 - BUFFER_WINDOW
    while (transcriptBuffer.length && transcriptBuffer[0].ts < cutoff) {
      transcriptBuffer.shift()
    }
  }

  function send(obj) {
    if (ws.readyState === ws.OPEN) {
      ws.send(JSON.stringify(obj))
    }
  }

  async function runAnalysis() {
    if (analyzing) return
    pruneBuffer()
    const transcript = rollingTranscript()
    if (transcript.split(/\s+/).filter(Boolean).length < MIN_WORDS) return

    analyzing = true
    try {
      const userMsg = `Previous topic: ${lastTopic || 'none'}\n\nTranscript:\n${transcript}`
      const response = await claude.messages.create({
        model: MODEL,
        max_tokens: 300,
        system: [
          {
            type: 'text',
            text: SYSTEM_PROMPT,
            cache_control: { type: 'ephemeral' },
          },
        ],
        messages: [{ role: 'user', content: userMsg }],
      })

      const u = response.usage
      const cacheHit = u.cache_read_input_tokens || 0
      const cacheWrite = u.cache_creation_input_tokens || 0
      if (cacheHit) console.log(`  [cache hit ${cacheHit} tok]`)
      else if (cacheWrite) console.log(`  [cache write ${cacheWrite} tok]`)

      const raw = response.content[0].text.trim()
      const result = JSON.parse(raw)

      if (result.topic_shift && result.topic) {
        send({ type: 'topic_shift', topic: result.topic })
        console.log(`── Topic shift → ${result.topic}`)
      }

      const { has_claim, confidence, query, topic } = result
      if (has_claim && (confidence === 'high' || confidence === 'medium') && query) {
        const label = topic || query
        console.log(`\n🏀 Claim (${confidence}) | ${label}`)
        console.log(`   Looking up: ${query}`)
        const stats = statmuseLookup(query)
        console.log(`   ${stats}\n`)
        lastTopic = label
        send({ type: 'claim', confidence, topic: label, query, stats })
      }
    } catch (err) {
      if (err instanceof SyntaxError) {
        // Claude occasionally prepends prose — ignore
      } else {
        console.error('[Claude error]', err.message)
        send({ type: 'error', message: err.message })
      }
    } finally {
      analyzing = false
    }
  }

  async function openDeepgram() {
    dgConn = deepgramClient.listen.live({
      model: 'nova-2',
      language: 'en-US',
      smart_format: true,
      punctuate: true,
      interim_results: false,
      endpointing: 600,
      encoding: 'linear16',
      sample_rate: 16000,
    })

    dgConn.on(LiveTranscriptionEvents.Open, () => {
      console.log('[server] Deepgram open')
      send({ type: 'status', state: 'listening' })
      analysisTimer = setInterval(runAnalysis, CLAUDE_INTERVAL * 1000)
    })

    dgConn.on(LiveTranscriptionEvents.Transcript, (data) => {
      const sentence = data.channel?.alternatives?.[0]?.transcript
      if (sentence && data.is_final) {
        transcriptBuffer.push({ ts: Date.now() / 1000, text: sentence })
        console.log(' ', sentence)
        send({ type: 'transcript', text: sentence })
      }
    })

    dgConn.on(LiveTranscriptionEvents.Error, (err) => {
      console.error('[Deepgram error]', err)
      send({ type: 'error', message: String(err) })
    })

    dgConn.on(LiveTranscriptionEvents.Close, () => {
      console.log('[server] Deepgram closed')
    })
  }

  openDeepgram().catch(err => {
    console.error('[server] Failed to open Deepgram:', err)
    send({ type: 'error', message: 'Failed to connect to Deepgram' })
  })

  ws.on('message', (data, isBinary) => {
    if (isBinary && dgConn) {
      dgConn.send(data)
    }
  })

  ws.on('close', () => {
    console.log('[server] browser disconnected')
    clearInterval(analysisTimer)
    if (dgConn) dgConn.finish()
  })
})

server.listen(PORT, () => {
  console.log(`Sports Debate server listening on http://localhost:${PORT}`)
})
