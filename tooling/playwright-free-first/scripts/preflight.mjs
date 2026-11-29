import process from 'node:process';
import { createRequire } from 'node:module';

const [major, minor, patch] = process.versions.node.split('.').map(Number);
const supported = major >= 22 && major < 27;

console.log(`Node.js: ${major}.${minor}.${patch}`);
console.log(`Platform: ${process.platform} ${process.arch}`);

if (!supported) {
  console.error('BLOCKED: use Node.js 22.x through 26.x. Node.js 24 LTS is the preferred baseline.');
  process.exit(2);
}

try {
  const require = createRequire(import.meta.url);
  const packageJson = require('@playwright/test/package.json');
  console.log(`@playwright/test: ${packageJson.version}`);
} catch {
  console.log('@playwright/test: not installed yet (expected before npm install).');
}

console.log('PREFLIGHT_PASS');
