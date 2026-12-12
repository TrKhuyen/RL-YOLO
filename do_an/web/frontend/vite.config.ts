import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// Dev: Vite (5173) chuyển /api và /static sang FastAPI (cổng 8010, đổi bằng RLYOLO_API) nên cookie đăng nhập cùng origin.
const api = { target: process.env.RLYOLO_API ?? 'http://127.0.0.1:8010', changeOrigin: false }

export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy: { '/api': api, '/static': api } },
  preview: { port: 5173, proxy: { '/api': api, '/static': api } },
  build: { chunkSizeWarningLimit: 1500 },
})
