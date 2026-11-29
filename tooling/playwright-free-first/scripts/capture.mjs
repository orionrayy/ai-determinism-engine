import { chromium } from '@playwright/test';
import { mkdir } from 'node:fs/promises';
import path from 'node:path';

const raw = process.argv[2];
if (!raw) {
  console.error('Usage: npm run capture -- https://example.com');
  process.exit(2);
}
let target;
try { target = new URL(raw); }
catch { console.error('Invalid URL. Provide a fully-qualified http:// or https:// URL.'); process.exit(2); }
if (!['http:', 'https:'].includes(target.protocol) || target.username || target.password) {
  console.error('Only HTTP(S) URLs without embedded username/password are accepted.');
  process.exit(2);
}
const outputDir = path.resolve('artifacts');
await mkdir(outputDir, { recursive: true });
const safeHost = target.hostname.replace(/[^a-zA-Z0-9.-]/g, '_');
const stamp = new Date().toISOString().replace(/[:.]/g, '-');
const outputPath = path.join(outputDir, `${safeHost}-${stamp}.png`);
let browser;
try {
  browser = await chromium.launch({ headless: true });
  const context = await browser.newContext({
    viewport: { width: 1440, height: 900 },
    locale: 'id-ID',
    timezoneId: 'Asia/Jakarta',
  });
  const page = await context.newPage();
  const response = await page.goto(target.href, { waitUntil: 'domcontentloaded', timeout: 30_000 });
  await page.screenshot({ path: outputPath, fullPage: true, animations: 'disabled' });
  console.log(JSON.stringify({
    status: response?.status() ?? null,
    finalUrl: page.url(),
    title: await page.title(),
    screenshot: outputPath,
  }, null, 2));
  await context.close();
} catch (error) {
  console.error('CAPTURE_FAILED:', error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
} finally { if (browser) await browser.close(); }
