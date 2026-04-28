import { useEffect, useRef, useState, useCallback } from 'react'
import { loadModel, detect, Detection } from './detector'
import { COCO_LABELS } from './cocoLabels'
import './App.css'

const MODEL_URL = '/yolov8n.onnx'

type Status = 'idle' | 'loading-model' | 'starting-camera' | 'running' | 'error'

export default function App() {
  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const offscreenRef = useRef<HTMLCanvasElement>(document.createElement('canvas'))
  const rafRef = useRef<number>(0)
  const runningRef = useRef(false)

  const [status, setStatus] = useState<Status>('idle')
  const [error, setError] = useState('')
  const [fps, setFps] = useState(0)
  const [detectionCount, setDetectionCount] = useState(0)

  const drawDetections = useCallback(
    (dets: Detection[], canvas: HTMLCanvasElement, videoW: number, videoH: number) => {
      const ctx = canvas.getContext('2d')!
      ctx.clearRect(0, 0, canvas.width, canvas.height)

      const scaleX = canvas.width / videoW
      const scaleY = canvas.height / videoH

      ctx.strokeStyle = '#00ff00'
      ctx.lineWidth = 2
      ctx.font = 'bold 14px monospace'

      for (const det of dets) {
        const x = det.x1 * scaleX
        const y = det.y1 * scaleY
        const w = (det.x2 - det.x1) * scaleX
        const h = (det.y2 - det.y1) * scaleY

        ctx.strokeRect(x, y, w, h)

        const label = `${COCO_LABELS[det.classId]} ${Math.round(det.score * 100)}%`
        const textW = ctx.measureText(label).width + 8
        const textH = 20

        ctx.fillStyle = '#00ff00'
        ctx.fillRect(x - 1, y - textH, textW, textH)

        ctx.fillStyle = '#000'
        ctx.fillText(label, x + 3, y - 5)
      }
    },
    [],
  )

  const startDetection = useCallback(async () => {
    try {
      setStatus('loading-model')
      await loadModel(MODEL_URL)

      setStatus('starting-camera')
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: 'user' },
      })

      const video = videoRef.current!
      video.srcObject = stream
      await new Promise<void>((res) => { video.onloadedmetadata = () => res() })
      await video.play()

      const canvas = canvasRef.current!
      canvas.width = video.videoWidth
      canvas.height = video.videoHeight

      const offscreen = offscreenRef.current
      offscreen.width = video.videoWidth
      offscreen.height = video.videoHeight

      setStatus('running')
      runningRef.current = true

      let frameCount = 0
      let lastFpsTime = performance.now()

      const loop = async () => {
        if (!runningRef.current) return

        const offCtx = offscreen.getContext('2d')!
        offCtx.drawImage(video, 0, 0, offscreen.width, offscreen.height)
        const imageData = offCtx.getImageData(0, 0, offscreen.width, offscreen.height)

        const dets = await detect(imageData, offscreen.width, offscreen.height)
        drawDetections(dets, canvas, offscreen.width, offscreen.height)
        setDetectionCount(dets.length)

        frameCount++
        const now = performance.now()
        if (now - lastFpsTime >= 1000) {
          setFps(frameCount)
          frameCount = 0
          lastFpsTime = now
        }

        rafRef.current = requestAnimationFrame(loop)
      }

      rafRef.current = requestAnimationFrame(loop)
    } catch (e) {
      setStatus('error')
      setError(e instanceof Error ? e.message : String(e))
    }
  }, [drawDetections])

  useEffect(() => {
    return () => {
      runningRef.current = false
      cancelAnimationFrame(rafRef.current)
      const video = videoRef.current
      if (video?.srcObject) {
        (video.srcObject as MediaStream).getTracks().forEach((t) => t.stop())
      }
    }
  }, [])

  const statusLabel: Record<Status, string> = {
    idle: 'Ready',
    'loading-model': 'Downloading YOLOv8n model (~6 MB)…',
    'starting-camera': 'Starting camera…',
    running: `Running — ${fps} FPS · ${detectionCount} object${detectionCount !== 1 ? 's' : ''}`,
    error: `Error: ${error}`,
  }

  return (
    <div className="app">
      <header>
        <h1>YOLO Object Detection</h1>
        <p className={`status status--${status}`}>{statusLabel[status]}</p>
      </header>

      <div className="viewport">
        <video ref={videoRef} className="video" muted playsInline />
        <canvas ref={canvasRef} className="overlay" />
      </div>

      {status === 'idle' && (
        <button className="start-btn" onClick={startDetection}>
          Start Detection
        </button>
      )}
    </div>
  )
}
