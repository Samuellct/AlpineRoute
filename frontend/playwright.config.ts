import { defineConfig, devices } from '@playwright/test'

// serveur de dev (window.__map expose), api et tuiles simulees dans e2e/mocks.ts
export default defineConfig({
  testDir: './e2e',
  // webgl logiciel sur les runners : le test des bascules y depasse la minute
  timeout: process.env.CI ? 120_000 : 60_000,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? 'github' : 'list',
  use: {
    baseURL: 'http://localhost:5179',
    viewport: { width: 1280, height: 800 },
  },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'], viewport: { width: 1280, height: 800 } } }],
  // le deuxieme sans cle maptiler ; la fausse cle ne sort jamais, tout est simule
  // le troisieme sert le build, avec la csp de nginx
  webServer: [
    { port: 5179, key: 'test', run: 'npm run dev --' },
    { port: 5180, key: '', run: 'npm run dev --' },
    { port: 5181, key: '', run: 'npx vite build --outDir node_modules/.e2e-dist && npx vite preview --outDir node_modules/.e2e-dist' },
  ].map(({ port, key, run }) => ({
    command: `${run} --port ${port} --strictPort`,
    url: `http://localhost:${port}`,
    env: { VITE_MAPTILER_KEY: key, VITE_CACHE_DIR: `node_modules/.vite-${port}` },
    reuseExistingServer: !process.env.CI,
    timeout: 60_000,
  })),
})
