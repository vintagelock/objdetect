#!/usr/bin/env node
// Run once after `npm install` to download the YOLO model and copy WASM files.
// Called automatically via the `prepare` npm script.

import fs from 'fs'
import path from 'path'
import { fileURLToPath } from 'url'

const __dirname = path.dirname(fileURLToPath(import.meta.url))
const root = path.resolve(__dirname, '..')
const publicDir = path.join(root, 'public')
const ortDist = path.join(root, 'node_modules', 'onnxruntime-web', 'dist')

const MODEL_URL = 'https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx'
const MODEL_FILE = path.join(publicDir, 'yolov8n.onnx')

fs.mkdirSync(publicDir, { recursive: true })

// --- Copy WASM + MJS loader files from node_modules ---
const ortFiles = fs.readdirSync(ortDist).filter(f => f.startsWith('ort-wasm'))
let copied = 0
for (const f of ortFiles) {
  const dest = path.join(publicDir, f)
  if (!fs.existsSync(dest)) {
    fs.copyFileSync(path.join(ortDist, f), dest)
    copied++
  }
}
if (copied) console.log(`Copied ${copied} onnxruntime-web WASM/MJS files to public/`)
else console.log('onnxruntime-web files already present, skipping copy')

// --- Download YOLO model ---
if (fs.existsSync(MODEL_FILE)) {
  console.log('Model already downloaded, skipping')
  process.exit(0)
}

console.log(`Downloading YOLOv8n model from ${MODEL_URL} …`)
const res = await fetch(MODEL_URL)
if (!res.ok) throw new Error(`Download failed: ${res.status} ${res.statusText}`)

const total = Number(res.headers.get('content-length') ?? 0)
let received = 0
let lastPct = -1

const chunks = []
for await (const chunk of res.body) {
  chunks.push(chunk)
  received += chunk.length
  if (total) {
    const pct = Math.floor((received / total) * 100)
    if (pct !== lastPct && pct % 10 === 0) {
      process.stdout.write(`\r  ${pct}%`)
      lastPct = pct
    }
  }
}
process.stdout.write('\n')

fs.writeFileSync(MODEL_FILE, Buffer.concat(chunks))
console.log(`Model saved to public/yolov8n.onnx (${(received / 1e6).toFixed(1)} MB)`)
