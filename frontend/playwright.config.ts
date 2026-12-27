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
  webServer: {
    command: 'npm run dev -- --port 5179 --strictPort',
    url: 'http://localhost:5179',
    reuseExistingServer: !process.env.CI,
    timeout: 60_000,
  },
})
