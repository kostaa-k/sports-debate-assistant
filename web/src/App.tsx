import { useEffect, useRef, useState, useCallback } from 'react'

type Status = 'idle' | 'connecting' | 'listening' | 'error'

interface TranscriptLine {
  id: number
  text: string
}

interface Claim {
  id: number
  confidence: 'high' | 'medium'
  topic: string
  query: string
  stats: string
  ts: Date
}

let _id = 0
const uid = () => ++_id

export default function App() {
  const [status, setStatus] = useState<Status>('idle')
  const [errorMsg, setErrorMsg] = useState<string>('')
  const [lines, setLines] = useState<TranscriptLine[]>([])
  const [claims, setClaims] = useState<Claim[]>([])
  const [currentTopic, setCurrentTopic] = useState<string | null>(null)

  const wsRef = useRef<WebSocket | null>(null)
  const audioCtxRef = useRef<AudioContext | null>(null)
  const processorRef = useRef<ScriptProcessorNode | null>(null)
  const transcriptEndRef = useRef<HTMLDivElement>(null)

  const stopAudio = useCallback(() => {
    processorRef.current?.disconnect()
    processorRef.current = null
    audioCtxRef.current?.close()
    audioCtxRef.current = null
  }, [])

  const startAudio = useCallback(() => {
    navigator.mediaDevices.getUserMedia({ audio: true, video: false }).then((stream) => {
      const ctx = new AudioContext({ sampleRate: 16000 })
      audioCtxRef.current = ctx

      const source = ctx.createMediaStreamSource(stream)
      const processor = ctx.createScriptProcessor(4096, 1, 1)
      processorRef.current = processor

      processor.onaudioprocess = (e) => {
        if (wsRef.current?.readyState !== WebSocket.OPEN) return
        const float32 = e.inputBuffer.getChannelData(0)
        const int16 = new Int16Array(float32.length)
        for (let i = 0; i < float32.length; i++) {
          int16[i] = Math.max(-32768, Math.min(32767, float32[i] * 32768))
        }
        wsRef.current.send(int16.buffer)
      }

      source.connect(processor)
      processor.connect(ctx.destination)
    }).catch((err) => {
      setStatus('error')
      setErrorMsg(`Microphone access denied: ${err.message}`)
    })
  }, [])

  const connect = useCallback(() => {
    if (wsRef.current) return
    setStatus('connecting')
    setLines([])
    setClaims([])
    setCurrentTopic(null)
    setErrorMsg('')

    const wsUrl = import.meta.env.DEV
      ? 'ws://localhost:3001/ws'
      : `wss://${location.host}/ws`

    const ws = new WebSocket(wsUrl)
    wsRef.current = ws

    ws.onmessage = (e) => {
      const msg = JSON.parse(e.data)

      if (msg.type === 'status' && msg.state === 'listening') {
        setStatus('listening')
        startAudio()
      } else if (msg.type === 'transcript') {
        setLines(prev => [...prev.slice(-199), { id: uid(), text: msg.text }])
      } else if (msg.type === 'claim') {
        setClaims(prev => [{ id: uid(), ...msg, ts: new Date() }, ...prev])
      } else if (msg.type === 'topic_shift') {
        setCurrentTopic(msg.topic)
      } else if (msg.type === 'error') {
        setStatus('error')
        setErrorMsg(msg.message)
      }
    }

    ws.onerror = () => {
      setStatus('error')
      setErrorMsg('WebSocket connection failed')
    }

    ws.onclose = () => {
      if (status !== 'error') setStatus('idle')
      stopAudio()
      wsRef.current = null
    }
  }, [startAudio, stopAudio, status])

  const disconnect = useCallback(() => {
    wsRef.current?.close()
    stopAudio()
    setStatus('idle')
  }, [stopAudio])

  // Auto-scroll transcript
  useEffect(() => {
    transcriptEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [lines])

  const statusLabel: Record<Status, string> = {
    idle: 'Ready',
    connecting: 'Connecting…',
    listening: 'Listening',
    error: 'Error',
  }

  return (
    <div className="app">
      <header className="header">
        <h1>Sports Debate Assistant</h1>
        <div className="controls">
          {currentTopic && (
            <span className="current-topic">Topic: {currentTopic}</span>
          )}
          <span className={`badge badge-${status}`}>{statusLabel[status]}</span>
          {status === 'idle' || status === 'error' ? (
            <button className="btn btn-start" onClick={connect}>Start</button>
          ) : (
            <button className="btn btn-stop" onClick={disconnect}>Stop</button>
          )}
        </div>
      </header>

      {status === 'error' && (
        <div className="error-bar">{errorMsg}</div>
      )}

      <main className="columns">
        <section className="panel panel-transcript">
          <h2>Live Transcript</h2>
          <div className="transcript-scroll">
            {lines.length === 0 && (
              <p className="empty">Transcript will appear here…</p>
            )}
            {lines.map(line => (
              <p key={line.id} className="transcript-line">{line.text}</p>
            ))}
            <div ref={transcriptEndRef} />
          </div>
        </section>

        <section className="panel panel-claims">
          <h2>Detected Claims</h2>
          {claims.length === 0 && (
            <p className="empty">Claims will appear when detected…</p>
          )}
          {claims.map(claim => (
            <div key={claim.id} className="claim-card">
              <div className="claim-header">
                <span className={`conf-badge conf-${claim.confidence}`}>
                  {claim.confidence}
                </span>
                <span className="claim-topic">{claim.topic}</span>
                <span className="claim-time">
                  {claim.ts.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}
                </span>
              </div>
              <p className="claim-query">{claim.query}</p>
              <p className="claim-stats">{claim.stats}</p>
            </div>
          ))}
        </section>
      </main>
    </div>
  )
}
