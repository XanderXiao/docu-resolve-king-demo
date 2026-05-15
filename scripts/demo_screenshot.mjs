import { chromium } from 'playwright';
import path from 'path';
import fs from 'fs';
import { fileURLToPath } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));

const OUTPUT_DIR = path.resolve(__dirname, '..', 'demo_screenshots');
fs.mkdirSync(OUTPUT_DIR, { recursive: true });

const GRADIO_URL = 'http://127.0.0.1:7860';

const QUERIES = [
  { name: '02_q1_text_exact', question: '键的尺寸公差应符合哪个标准的规定？', wait: 15000 },
  { name: '03_q2_table', question: '键槽宽度公差带是什么？', wait: 15000 },
  { name: '04_q4_unanswerable', question: '键的热处理硬度是多少？', wait: 12000 },
  { name: '05_q5_metadata', question: '这个标准的编号和发布年份是什么？', wait: 15000 },
];

async function takeScreenshots() {
  const browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });

  // 1. Homepage
  console.log('Loading Gradio UI...');
  await page.goto(GRADIO_URL, { waitUntil: 'domcontentloaded', timeout: 30000 });
  await page.waitForTimeout(5000);
  await page.screenshot({ path: path.join(OUTPUT_DIR, '01_homepage.png'), fullPage: true });
  console.log('Saved: 01_homepage.png');

  // 2-N. Query screenshots
  for (const shot of QUERIES) {
    console.log(`\nQuerying: ${shot.question}`);

    // Find the question input (not the disabled ingest info)
    const questionInput = page.locator('input[placeholder*="问题"], textarea[placeholder*="问题"]').first();
    if (await questionInput.count() === 0) {
      console.error('Could not find question input!');
      continue;
    }

    // Clear and fill the question
    await questionInput.click();
    await questionInput.fill('');
    await questionInput.fill(shot.question);
    await page.waitForTimeout(300);

    // Click submit button
    const submitBtn = page.getByRole('button', { name: '提交' }).first();
    if (await submitBtn.count() > 0) {
      await submitBtn.click();
    } else {
      console.error('Submit button not found!');
      continue;
    }

    // Wait for response
    await page.waitForTimeout(shot.wait);

    // Screenshot the full page
    await page.screenshot({ path: path.join(OUTPUT_DIR, `${shot.name}.png`), fullPage: true });
    console.log(`Saved: ${shot.name}.png`);

    // Clear for next query
    const clearBtn = page.getByRole('button', { name: '清除' }).first();
    if (await clearBtn.count() > 0) {
      await clearBtn.click();
      await page.waitForTimeout(500);
    }
  }

  await browser.close();
  console.log(`\nAll screenshots saved to ${OUTPUT_DIR}`);
}

takeScreenshots().catch(err => {
  console.error('Screenshot error:', err.message);
  process.exit(1);
});
