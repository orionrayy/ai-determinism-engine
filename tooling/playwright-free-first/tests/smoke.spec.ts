import { test, expect } from '@playwright/test';

const taskBoard = `<!doctype html>
<html lang="id"><head><meta charset="utf-8"><title>Task Board Smoke Test</title></head>
<body><main><h1>Daftar Tugas</h1>
<form aria-label="Tambah tugas"><label for="task">Nama tugas</label>
<input id="task" name="task" required maxlength="120" />
<button type="submit">Tambah tugas</button></form>
<p id="empty">Belum ada tugas.</p><ul aria-label="Daftar tugas"></ul>
<output aria-label="Jumlah tugas">0</output></main>
<script>
const form = document.querySelector('form');
const input = document.querySelector('#task');
const list = document.querySelector('ul');
const output = document.querySelector('output');
form.addEventListener('submit', (event) => {
  event.preventDefault();
  const name = input.value.trim();
  if (!name) return;
  const item = document.createElement('li');
  const checkbox = document.createElement('input');
  checkbox.type = 'checkbox';
  checkbox.setAttribute('aria-label', 'Tandai selesai: ' + name);
  const text = document.createElement('span');
  text.textContent = name;
  item.append(checkbox, text);
  list.append(item);
  output.textContent = String(list.children.length);
  document.querySelector('#empty').hidden = true;
  input.value = '';
});
</script></body></html>`;

test.describe('Local Playwright health checks', () => {
  test.beforeEach(async ({ page }) => { await page.setContent(taskBoard); });

  test('adds a task and updates the visible task count', async ({ page }) => {
    await page.getByRole('textbox', { name: 'Nama tugas' }).fill('Periksa rangkaian Wokwi');
    await page.getByRole('button', { name: 'Tambah tugas' }).click();
    await expect(page.getByRole('listitem')).toContainText('Periksa rangkaian Wokwi');
    await expect(page.getByLabel('Jumlah tugas')).toHaveText('1');
    await expect(page.getByText('Belum ada tugas.')).toBeHidden();
  });

  test('marks a task complete through its accessible checkbox', async ({ page }) => {
    await page.getByRole('textbox', { name: 'Nama tugas' }).fill('Validasi Serial Monitor');
    await page.getByRole('button', { name: 'Tambah tugas' }).click();
    const checkbox = page.getByRole('checkbox', { name: 'Tandai selesai: Validasi Serial Monitor' });
    await checkbox.check();
    await expect(checkbox).toBeChecked();
  });

  test('does not add an empty task', async ({ page }) => {
    await page.getByRole('button', { name: 'Tambah tugas' }).click();
    await expect(page.getByRole('listitem')).toHaveCount(0);
    await expect(page.getByLabel('Jumlah tugas')).toHaveText('0');
  });

  test('uses the expected page title and primary heading', async ({ page }) => {
    await expect(page).toHaveTitle('Task Board Smoke Test');
    await expect(page.getByRole('heading', { name: 'Daftar Tugas', level: 1 })).toBeVisible();
  });
});
