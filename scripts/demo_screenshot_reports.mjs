import { chromium } from 'playwright';
import path from 'path';
import { fileURLToPath } from 'url';
import fs from 'fs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const OUTPUT_DIR = path.resolve(__dirname, '..', 'demo_screenshots');

const REPORTS = [
  'eval_report.html',
  'test_report.html',
  'ingestion_report.html',
];

async function screenshotReports() {
  const browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });

  for (const report of REPORTS) {
    const filePath = path.join(OUTPUT_DIR, report);
    if (!fs.existsSync(filePath)) {
      console.log(`Skipping ${report} (not found)`);
      continue;
    }
    const url = `file://${filePath}`;
    await page.goto(url, { waitUntil: 'domcontentloaded' });
    await page.waitForTimeout(500);
    const name = report.replace('.html', '.png');
    await page.screenshot({ path: path.join(OUTPUT_DIR, name), fullPage: true });
    console.log(`Saved: ${name}`);
  }

  await browser.close();
  console.log('Done.');
}

screenshotReports().catch(err => {
  console.error('Error:', err.message);
  process.exit(1);
});
