import { defineConfig } from 'vitest/config'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { readFileSync } from 'node:fs'
import { loadEnv } from 'vite'

// npm run preview : la meme csp qu'en ligne
const csp = readFileSync(new URL('./nginx.conf', import.meta.url), 'utf8').match(/set \$csp "([^"]+)"/)?.[1] ?? ''

export default defineConfig(({ mode }) => ({
  plugins: [react(), tailwindcss()],
  build: {
    minify: mode !== 'e2e',    // les tests comptent les rendus par nom de composant
    // la carte change rarement et pese lourd : son propre fichier, seul au-dessus de 500 ko
    chunkSizeWarningLimit: 1300,
    rolldownOptions: { output: { codeSplitting: { groups: [{ name: 'maplibre', test: /node_modules[\\/]maplibre-gl/ }] } } },
  },
  test: { include: ['src/**/*.test.ts'] },
  preview: { headers: { 'Content-Security-Policy': csp } },
  server: {
    // port pris : on s'arrete, on ne se glisse pas a cote. ALPINEROUTE_DEV_PORT dans le .env du depot pour en changer
    port: Number(loadEnv(mode, '..', 'ALPINEROUTE_').ALPINEROUTE_DEV_PORT ?? 5173),
    strictPort: true,
    // proxy dev: le front appelle /api/calculate, le backend ecoute sur /calculate, le rewrite enleve le prefix /api avant de transmettre a uvicorn
    // en prod (docker), c'est nginx qui fait la meme chose via le trailing slash dans proxy_pass http://backend:8000/
    proxy: {
      '/api': {
        target: process.env.ALPINEROUTE_API ?? 'http://localhost:8000',
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
    },
  },
}))
