import { defineConfig, devices } from '@playwright/test';

const isCI = Boolean(process.env.CI);
const requestedWorkers = Number(process.env.PW_WORKERS ?? '1');

if (!Number.isSafeInteger(requestedWorkers) || requestedWorkers < 1 || requestedWorkers > 4) {
  throw new Error('PW_WORKERS must be an integer from 1 to 4.');
}

export default defineConfig({
  testDir: './tests',
  testMatch: '**/*.spec.ts',
  fullyParallel: false,
  forbidOnly: isCI,
  retries: isCI ? 1 : 0,
  workers: isCI ? 1 : requestedWorkers,
  timeout: 30_000,
  expect: { timeout: 5_000 },
  reporter: [
    ['list'],
    ['html', { outputFolder: 'playwright-report', open: 'never' }],
  ],
  outputDir: 'test-results',
  use: {
    ...devices['Desktop Chrome'],
    baseURL: process.env.PW_BASE_URL || undefined,
    headless: process.env.PW_HEADED !== '1',
    locale: 'id-ID',
    timezoneId: 'Asia/Jakarta',
    colorScheme: 'light',
    actionTimeout: 10_000,
    navigationTimeout: 20_000,
    screenshot: 'only-on-failure',
    trace: 'retain-on-failure',
    video: 'retain-on-failure',
    ignoreHTTPSErrors: false,
    acceptDownloads: false,
  },
  projects: [
    { name: 'chromium', use: { ...devices['Desktop Chrome'] } },
  ],
});
