import { chromium } from '@playwright/test';

let browser;
try {
  browser = await chromium.launch({ headless: true });
  const context = await browser.newContext({ locale: 'id-ID', timezoneId: 'Asia/Jakarta' });
  const page = await context.newPage();
  await page.setContent(`<!doctype html>
<html lang="id"><head><meta charset="utf-8"><title>Playwright Doctor</title></head>
<body><main><h1>Playwright Doctor</h1><button type="button" id="probe">Jalankan pemeriksaan</button>
<output id="status">BELUM_DIUJI</output></main>
<script>document.querySelector('#probe').addEventListener('click', () => {
document.querySelector('#status').textContent = 'BROWSER_OK'; });</script></body></html>`);
  await page.getByRole('button', { name: 'Jalankan pemeriksaan' }).click();
  const status = await page.locator('#status').innerText();
  if (status !== 'BROWSER_OK') throw new Error(`Browser interaction assertion failed: ${status}`);
  console.log(`DOCTOR_PASS | Chromium ${browser.version()} | local DOM interaction verified`);
  await context.close();
} catch (error) {
  console.error('DOCTOR_FAIL:', error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
} finally {
  if (browser) await browser.close();
}
