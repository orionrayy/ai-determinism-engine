import { chromium } from '@playwright/test';
import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';

function validateWokwiUrl(raw) {
  const url = new URL(raw);
  const host = url.hostname.toLowerCase();
  const allowed = host === 'wokwi.com' || host.endsWith('.wokwi.com');
  if (url.protocol !== 'https:' || !allowed || url.username || url.password || url.port) {
    throw new Error('Only HTTPS URLs on wokwi.com or its subdomains are accepted; embedded credentials and custom ports are forbidden.');
  }
  return url;
}

const raw = process.env.WOKWI_URL || 'https://wokwi.com/';
let target;
try {
  target = validateWokwiUrl(raw);
} catch (error) {
  console.error('WOKWI_URL_BLOCKED:', error instanceof Error ? error.message : String(error));
  process.exit(2);
}

const outputDir = path.resolve('artifacts/wokwi-inspection');
await mkdir(outputDir, { recursive: true });
const screenshotPath = path.join(outputDir, 'wokwi-page.png');
const reportPath = path.join(outputDir, 'inspection.json');
const consoleMessages = [];
const pageErrors = [];
const failedRequests = [];
let browser;

try {
  browser = await chromium.launch({ headless: true });
  const context = await browser.newContext({
    viewport: { width: 1440, height: 1000 },
    deviceScaleFactor: 1,
    locale: 'id-ID',
    timezoneId: 'Asia/Jakarta',
    colorScheme: 'light',
  });
  const page = await context.newPage();
  page.on('console', message => {
    if (message.type() === 'error' && consoleMessages.length < 40) {
      consoleMessages.push(message.text().slice(0, 500));
    }
  });
  page.on('pageerror', error => {
    if (pageErrors.length < 20) pageErrors.push(error.message.slice(0, 500));
  });
  page.on('requestfailed', request => {
    if (failedRequests.length < 30) {
      failedRequests.push({ url: request.url().slice(0, 500), error: request.failure()?.errorText ?? 'unknown' });
    }
  });
  await page.route('**/*', async route => {
    const request = route.request();
    if (request.isNavigationRequest()) {
      try {
        const next = validateWokwiUrl(request.url());
        await route.continue();
      } catch {
        await route.abort('blockedbyclient');
      }
    } else {
      await route.continue();
    }
  });

  const response = await page.goto(target.href, { waitUntil: 'domcontentloaded', timeout: 45_000 });
  await page.waitForTimeout(4_000);
  await page.screenshot({ path: screenshotPath, fullPage: false, animations: 'disabled' });

  const report = {
    status: 'INSPECTION_COMPLETED',
    mode: 'READ_ONLY',
    requestedUrl: target.href,
    finalUrl: page.url(),
    httpStatus: response?.status() ?? null,
    pageTitle: await page.title(),
    headings: await page.locator('h1,h2,h3').allTextContents().catch(() => []),
    visibleText: (await page.locator('body').innerText().catch(() => '')).slice(0, 8_000),
    viewport: { width: 1440, height: 1000 },
    browser: { name: 'Chromium', version: browser.version() },
    consoleErrors: consoleMessages,
    pageErrors,
    failedRequests,
    screenshot: screenshotPath,
    note: 'This job only opens and inspects the Wokwi page. It does not sign in, save a project, change wiring, edit firmware, or start a simulation.',
  };
  await writeFile(reportPath, JSON.stringify(report, null, 2), 'utf8');
  console.log(JSON.stringify({
    status: report.status,
    mode: report.mode,
    httpStatus: report.httpStatus,
    pageTitle: report.pageTitle,
    finalUrl: report.finalUrl,
    screenshot: screenshotPath,
    report: reportPath,
    consoleErrorCount: consoleMessages.length,
    pageErrorCount: pageErrors.length,
    failedRequestCount: failedRequests.length,
  }, null, 2));
  await context.close();
} catch (error) {
  const report = {
    status: 'INSPECTION_FAILED',
    mode: 'READ_ONLY',
    requestedUrl: target.href,
    error: error instanceof Error ? error.message : String(error),
    consoleErrors: consoleMessages,
    pageErrors,
    failedRequests,
  };
  await writeFile(reportPath, JSON.stringify(report, null, 2), 'utf8').catch(() => {});
  console.error('WOKWI_INSPECTION_FAILED:', report.error);
  process.exitCode = 1;
} finally {
  if (browser) await browser.close();
}
