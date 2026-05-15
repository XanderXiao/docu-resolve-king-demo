import { chromium } from 'playwright';
import path from 'path';
import { fileURLToPath } from 'url';
import fs from 'fs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const OUTPUT_DIR = path.resolve(__dirname, '..', 'demo_screenshots');
fs.mkdirSync(OUTPUT_DIR, { recursive: true });

const GRADIO_URL = 'http://127.0.0.1:7860';

// 7 questions: includes table, unanswerable, and various answerable types
const QUERIES = [
  { name: 'demo_q1_standard', question: '这个标准的编号和发布年份是什么？', wait: 20000 },
  { name: 'demo_q2_text', question: '键的尺寸公差应符合哪个标准的规定？', wait: 20000 },
  { name: 'demo_q3_strength', question: '键的抗拉强度应大于等于多少？', wait: 20000 },
  { name: 'demo_q4_comprehensive', question: '标准中提到哪些规范性引用文件？', wait: 20000 },
  { name: 'demo_q5_inspection', question: '文档中提到了哪些检验方法？', wait: 20000 },
  { name: 'demo_q6_types', question: '标准适用于哪些类型的键？', wait: 30000 },
  { name: 'demo_q7_unanswerable', question: '键的热处理硬度是多少？', wait: 15000 },
];

async function takeScreenshots() {
  const browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });

  console.log('Loading Gradio UI...');
  await page.goto(GRADIO_URL, { waitUntil: 'domcontentloaded', timeout: 30000 });
  await page.waitForTimeout(5000);

  for (const shot of QUERIES) {
    console.log(`\nQuerying: ${shot.question}`);

    const questionInput = page.locator('input[placeholder*="问题"], textarea[placeholder*="问题"]').first();
    if (await questionInput.count() === 0) {
      console.error('Could not find question input!');
      continue;
    }

    await questionInput.click();
    await questionInput.fill('');
    await questionInput.fill(shot.question);
    await page.waitForTimeout(300);

    const submitBtn = page.getByRole('button', { name: '提交' }).first();
    if (await submitBtn.count() > 0) {
      await submitBtn.click();
    } else {
      console.error('Submit button not found!');
      continue;
    }

    await page.waitForTimeout(shot.wait);
    await page.screenshot({ path: path.join(OUTPUT_DIR, `${shot.name}.png`), fullPage: true });
    console.log(`Saved: ${shot.name}.png`);

    const clearBtn = page.getByRole('button', { name: '清除' }).first();
    if (await clearBtn.count() > 0) {
      await clearBtn.click();
      await page.waitForTimeout(1000);
    }
  }

  await browser.close();
  console.log(`\nAll screenshots saved to ${OUTPUT_DIR}`);
}

takeScreenshots().catch(err => {
  console.error('Screenshot error:', err.message);
  process.exit(1);
});
