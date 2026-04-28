import * as ort from 'onnxruntime-web'

export interface Detection {
  x1: number
  y1: number
  x2: number
  y2: number
  score: number
  classId: number
}

const INPUT_W = 640
const INPUT_H = 640
const CONF_THRESHOLD = 0.35
const IOU_THRESHOLD = 0.45

let session: ort.InferenceSession | null = null

export async function loadModel(modelUrl: string): Promise<void> {
  ort.env.wasm.wasmPaths = '/'
  // Multi-threaded WASM spawns a Worker that can't import the .mjs loader from
  // the Vite dev middleware, so keep WASM single-threaded.
  // WebGPU/WebGL are tried first and give the FPS gains instead.
  ort.env.wasm.numThreads = 1

  const providers: ort.InferenceSession.ExecutionProviderConfig[] = []
  if ('gpu' in navigator) providers.push('webgpu')
  providers.push('webgl', 'wasm')

  session = await ort.InferenceSession.create(modelUrl, {
    executionProviders: providers,
    graphOptimizationLevel: 'all',
  })
}

export async function detect(
  imageData: ImageData,
  origW: number,
  origH: number,
): Promise<Detection[]> {
  if (!session) throw new Error('Model not loaded')

  const input = preprocess(imageData)
  const tensor = new ort.Tensor('float32', input, [1, 3, INPUT_H, INPUT_W])
  const inputName = session.inputNames[0]
  const results = await session.run({ [inputName]: tensor })
  const output = results[session.outputNames[0]]

  // Handle both [1, 84, 8400] and [1, 8400, 84] output layouts
  const dims = output.dims
  const transposed = dims[1] === 8400 && dims[2] === 84
  return postprocess(output.data as Float32Array, origW, origH, transposed)
}

function preprocess(imageData: ImageData): Float32Array {
  const { data, width, height } = imageData
  const scaleX = width / INPUT_W
  const scaleY = height / INPUT_H
  const float32 = new Float32Array(3 * INPUT_W * INPUT_H)
  const rOff = 0
  const gOff = INPUT_W * INPUT_H
  const bOff = 2 * INPUT_W * INPUT_H

  for (let y = 0; y < INPUT_H; y++) {
    for (let x = 0; x < INPUT_W; x++) {
      const srcX = Math.min(Math.floor(x * scaleX), width - 1)
      const srcY = Math.min(Math.floor(y * scaleY), height - 1)
      const srcIdx = (srcY * width + srcX) * 4
      const dstIdx = y * INPUT_W + x
      float32[rOff + dstIdx] = data[srcIdx] / 255
      float32[gOff + dstIdx] = data[srcIdx + 1] / 255
      float32[bOff + dstIdx] = data[srcIdx + 2] / 255
    }
  }
  return float32
}

function postprocess(
  raw: Float32Array,
  origW: number,
  origH: number,
  transposed: boolean,
): Detection[] {
  const numBoxes = 8400
  const numClasses = 80
  const scaleX = origW / INPUT_W
  const scaleY = origH / INPUT_H
  const detections: Detection[] = []

  for (let i = 0; i < numBoxes; i++) {
    let cx: number, cy: number, bw: number, bh: number
    let maxScore = 0
    let classId = 0

    if (transposed) {
      // layout [1, 8400, 84]: row = box, cols = [cx, cy, w, h, c0..c79]
      const base = i * (4 + numClasses)
      cx = raw[base]
      cy = raw[base + 1]
      bw = raw[base + 2]
      bh = raw[base + 3]
      for (let c = 0; c < numClasses; c++) {
        const s = raw[base + 4 + c]
        if (s > maxScore) { maxScore = s; classId = c }
      }
    } else {
      // layout [1, 84, 8400]: row = feature, col = box
      cx = raw[0 * numBoxes + i]
      cy = raw[1 * numBoxes + i]
      bw = raw[2 * numBoxes + i]
      bh = raw[3 * numBoxes + i]
      for (let c = 0; c < numClasses; c++) {
        const s = raw[(4 + c) * numBoxes + i]
        if (s > maxScore) { maxScore = s; classId = c }
      }
    }

    if (maxScore < CONF_THRESHOLD) continue

    detections.push({
      x1: (cx - bw / 2) * scaleX,
      y1: (cy - bh / 2) * scaleY,
      x2: (cx + bw / 2) * scaleX,
      y2: (cy + bh / 2) * scaleY,
      score: maxScore,
      classId,
    })
  }

  return nms(detections, IOU_THRESHOLD)
}

function iou(a: Detection, b: Detection): number {
  const ix1 = Math.max(a.x1, b.x1)
  const iy1 = Math.max(a.y1, b.y1)
  const ix2 = Math.min(a.x2, b.x2)
  const iy2 = Math.min(a.y2, b.y2)
  const inter = Math.max(0, ix2 - ix1) * Math.max(0, iy2 - iy1)
  const aArea = (a.x2 - a.x1) * (a.y2 - a.y1)
  const bArea = (b.x2 - b.x1) * (b.y2 - b.y1)
  return inter / (aArea + bArea - inter)
}

function nms(dets: Detection[], threshold: number): Detection[] {
  dets.sort((a, b) => b.score - a.score)
  const keep: Detection[] = []
  const suppressed = new Uint8Array(dets.length)
  for (let i = 0; i < dets.length; i++) {
    if (suppressed[i]) continue
    keep.push(dets[i])
    for (let j = i + 1; j < dets.length; j++) {
      if (!suppressed[j] && iou(dets[i], dets[j]) > threshold) suppressed[j] = 1
    }
  }
  return keep
}
