import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  // The dev tester loads sample images from ../data.
  server: { fs: { allow: ['..'] } },
})
