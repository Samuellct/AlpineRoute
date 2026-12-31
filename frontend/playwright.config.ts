import { defineConfig, devices } from '@playwright/test'

// le build est servi (window.__map expose), api et tuiles simulees dans e2e/mocks.ts
export default defineConfig({
  testDir: './e2e',
  // webgl logiciel sur les runners : le test des bascules y depasse la minute
  timeout: process.env.CI ? 120_000 : 60_000,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? 'github' : 'list',
  // le rendu webgl prend tout le processeur : trop de pages a la fois et les clics attendent
  workers: process.env.CI ? undefined : 6,
  expect: { timeout: 10_000 },
  use: {
    // sur le PC, la vraie carte graphique ; la CI n'en a pas
    launchOptions: process.platform === 'win32' ? { args: ['--use-angle=d3d11', '--ignore-gpu-blocklist', '--enable-gpu'] } : {},
    baseURL: 'http://localhost:5179',
    viewport: { width: 1280, height: 800 },
  },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'], viewport: { width: 1280, height: 800 } } }],
  // trois builds : avec les reperes de test (mode e2e), pareil sans cle maptiler, et celui de prod
  // la fausse cle ne sort jamais, tout est simule. npm run preview pose la csp de nginx
  webServer: [
    { port: 5179, key: 'test', mode: 'e2e' },
    { port: 5180, key: '', mode: 'e2e' },
    { port: 5181, key: '', mode: 'production' },
  ].map(({ port, key, mode }) => ({
    command: `npx vite build --mode ${mode} --outDir node_modules/.e2e/${port} --logLevel warn --bypass-lock && npx vite preview --outDir node_modules/.e2e/${port} --port ${port} --strictPort --bypass-lock`,
    url: `http://localhost:${port}`,
    env: { VITE_MAPTILER_KEY: key },
    reuseExistingServer: false,
    timeout: 60_000,
  })),
})
