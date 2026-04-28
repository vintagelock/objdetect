import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import path from 'path'
import fs from 'fs'

const ortDistDir = path.resolve('./node_modules/onnxruntime-web/dist')

export default defineConfig({
  plugins: [
    react(),
    // Serve onnxruntime-web .mjs loader files from node_modules so Vite
    // can handle them as proper ES modules (public/ can't serve dynamic imports).
    {
      name: 'ort-mjs-serve',
      configureServer(server) {
        server.middlewares.use((req, res, next) => {
          if (req.url?.match(/\/ort-wasm.*\.mjs(\?.*)?$/)) {
            const filename = req.url.replace(/\?.*$/, '').slice(1)
            const filePath = path.join(ortDistDir, filename)
            if (fs.existsSync(filePath)) {
              res.setHeader('Content-Type', 'application/javascript')
              res.setHeader('Cross-Origin-Resource-Policy', 'cross-origin')
              fs.createReadStream(filePath).pipe(res)
              return
            }
          }
          next()
        })
      },
    },
  ],
  optimizeDeps: {
    exclude: ['onnxruntime-web'],
  },
  server: {
    headers: {
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Cross-Origin-Embedder-Policy': 'require-corp',
    },
  },
})
