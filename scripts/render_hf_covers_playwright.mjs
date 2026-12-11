/**
 * Studio-grade Hugging Face Cover Banner Compositor (Nano Banana 3 Art + Official v2.2 SVG Brand Marks).
 *
 * Usage:
 *   node scripts/render_hf_covers_playwright.mjs <jobs.json>
 *
 * Each job object:
 *   {
 *     "output": "C:/.../assets/iteracompute-cover.png",
 *     "artPath": "f:/工作/opc/海外赚钱/models-training/assets/hf_art/qwen4-moe.jpg",
 *     "variant": "model" | "org" | "dataset",
 *     "pill": "NVFP4 · W4A16",
 *     "pillColor": "#087DFF",
 *     "title": "Qwen4-35B-A3B",
 *     "accent": "NVFP4 Mixed-Precision",
 *     "accentColor": "#38A3FF",
 *     "subtitle": "56.8B Sparse MoE + Bit-Exact FP8 PLE on a Single 32 GB RTX 5090",
 *     "kpis": [
 *       {"label": "GPU WEIGHTS", "value": "24.58 GiB", "sub": "-63.7% vs BF16"},
 *       {"label": "MEAN SQNR", "value": "20.48 dB", "sub": "30,720 experts"},
 *       {"label": "TARGET GPU", "value": "1× 32 GB", "sub": "RTX 5090 ready"}
 *     ],
 *     "footerRight": "vLLM Ready · Verified SHA256SUMS"
 *   }
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '..');
const require = createRequire(import.meta.url);

// Resolve Playwright from workspace ecosystem or global install
const playwrightCandidates = [
  'playwright',
  path.resolve(repoRoot, '../LLMProxy-website-v2/portal-web/node_modules/playwright'),
  path.resolve(repoRoot, '../LLMProxy/portal-web/node_modules/playwright'),
];

let chromium;
for (const candidate of playwrightCandidates) {
  try {
    ({ chromium } = require(candidate));
    break;
  } catch {
    // continue searching
  }
}
if (!chromium) {
  throw new Error('Could not locate playwright module in local candidates.');
}

function escapeHtml(s) {
  return String(s ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

async function toDataUri(filePath, mime) {
  const buf = await fs.readFile(filePath);
  return `data:${mime};base64,${buf.toString('base64')}`;
}

function buildHtml(job, assets) {
  const isOrg = job.variant === 'org';
  const titleSize = isOrg ? 58 : (job.title.length > 22 ? 42 : job.title.length > 16 ? 48 : 54);
  const kpiCards = (job.kpis || []).slice(0, 3).map((k) => `
    <div class="kpi">
      <div class="kpi-label">${escapeHtml(k.label)}</div>
      <div class="kpi-val" style="color:${escapeHtml(k.color || '#F8FAFC')}">${escapeHtml(k.value)}</div>
      ${k.sub ? `<div class="kpi-sub">${escapeHtml(k.sub)}</div>` : ''}
    </div>
  `).join('');

  const orgIteraBotChip = isOrg ? `
    <div class="footer-chip">
      <img src="${assets.iterabotIcon}" alt="IteraBot" />
      <span>IteraBot Desktop AI Assistant</span>
    </div>
  ` : `
    <div class="footer-right">${escapeHtml(job.footerRight || 'iteracompute.com · IteraBot')}</div>
  `;

  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body { width: 1280px; height: 640px; overflow: hidden; background: #070A12; }
  .card {
    position: relative;
    width: 1280px;
    height: 640px;
    overflow: hidden;
    background: #070A12;
    color: #F8FAFC;
    font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, "Helvetica Neue", sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .art {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
    object-position: right center;
  }
  /* Seamless multi-stop obsidian fade so typography sits on spotless #070A12 while Nano Banana 3 art shines on the right */
  .veil {
    position: absolute;
    inset: 0;
    background:
      linear-gradient(90deg,
        #070A12 0%,
        #070A12 34%,
        rgba(7, 10, 18, 0.94) 45%,
        rgba(7, 10, 18, 0.56) 58%,
        rgba(7, 10, 18, 0.14) 74%,
        rgba(7, 10, 18, 0.0) 100%),
      radial-gradient(640px 360px at 8% 0%, rgba(8, 125, 255, 0.14), transparent 72%),
      radial-gradient(520px 260px at 42% 100%, rgba(99, 102, 241, 0.08), transparent 75%);
  }
  /* Hairline top prism light bar + subtle 1.5px glass rim */
  .rim {
    position: absolute;
    inset: 0;
    border-radius: 0;
    box-shadow: inset 0 0 0 1.5px rgba(255, 255, 255, 0.08);
    pointer-events: none;
  }
  .top-glow {
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #0055FF 0%, #087DFF 35%, #45C4FF 65%, rgba(99, 102, 241, 0.35) 100%);
  }
  .content {
    position: relative;
    z-index: 2;
    width: 790px;
    height: 100%;
    padding: 46px 0 38px 56px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }
  .top-bar {
    display: flex;
    align-items: center;
    gap: 18px;
  }
  .brand-wordmark {
    height: 30px;
    width: auto;
    display: block;
  }
  .divider-v {
    width: 1px;
    height: 22px;
    background: rgba(148, 163, 184, 0.28);
  }
  .pill {
    display: inline-flex;
    align-items: center;
    padding: 6px 14px;
    border-radius: 999px;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #F8FAFC;
    background: rgba(8, 125, 255, 0.18);
    border: 1px solid rgba(56, 163, 255, 0.45);
    box-shadow: 0 0 24px rgba(8, 125, 255, 0.18);
  }
  .hero-block {
    margin-top: 8px;
  }
  h1 {
    font-size: ${titleSize}px;
    font-weight: 700;
    line-height: 1.08;
    letter-spacing: -0.03em;
    color: #F8FAFC;
    text-shadow: 0 4px 24px rgba(0, 0, 0, 0.55);
  }
  .accent-line {
    margin-top: 10px;
    font-size: 24px;
    font-weight: 600;
    letter-spacing: -0.015em;
    color: ${escapeHtml(job.accentColor || '#38A3FF')};
  }
  .subtitle {
    margin-top: 14px;
    max-width: 650px;
    font-size: 18px;
    line-height: 1.48;
    color: #CBD5E1;
    font-weight: 400;
  }
  .kpis {
    display: flex;
    gap: 14px;
    margin-top: 16px;
    max-width: 650px;
  }
  .kpi {
    flex: 1 1 0;
    min-width: 185px;
    padding: 14px 18px;
    border-radius: 14px;
    background: rgba(13, 19, 34, 0.80);
    border: 1px solid rgba(148, 163, 184, 0.16);
    backdrop-filter: blur(12px);
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.32);
  }
  .kpi-label {
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #94A3B8;
  }
  .kpi-val {
    margin-top: 6px;
    font-size: 25px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #F8FAFC;
    white-space: nowrap;
  }
  .kpi-sub {
    margin-top: 3px;
    font-size: 12.5px;
    font-weight: 500;
    color: #34D399;
  }
  .footer {
    width: 1168px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-top: 16px;
    border-top: 1px solid rgba(148, 163, 184, 0.14);
    font-size: 13.5px;
    color: #94A3B8;
  }
  .footer-left {
    display: flex;
    align-items: center;
    gap: 14px;
    font-family: "Cascadia Mono", "Consolas", monospace;
    font-size: 12.5px;
  }
  .footer-domain { color: #38A3FF; font-weight: 600; }
  .footer-dot { opacity: 0.4; }
  .footer-right {
    font-size: 13px;
    font-weight: 500;
    color: #CBD5E1;
    padding: 4px 12px;
    border-radius: 999px;
    background: rgba(7, 10, 18, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.18);
  }
  .footer-chip {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 5px 14px 5px 8px;
    border-radius: 999px;
    background: rgba(7, 10, 18, 0.80);
    border: 1px solid rgba(56, 163, 255, 0.28);
    color: #F8FAFC;
    font-size: 13px;
    font-weight: 600;
  }
  .footer-chip img { width: 22px; height: 22px; border-radius: 5px; display: block; }
</style>
</head>
<body>
  <div class="card">
    <img class="art" src="${assets.artUri}" alt="" />
    <div class="veil"></div>
    <div class="top-glow"></div>
    <div class="content">
      <div class="top-bar">
        <img class="brand-wordmark" src="${assets.wordmarkDark}" alt="IteraCompute" />
        <div class="divider-v"></div>
        <div class="pill" style="border-color:${escapeHtml(job.pillColor || '#087DFF')}88;background:${escapeHtml(job.pillColor || '#087DFF')}26">${escapeHtml(job.pill || 'OPEN-WEIGHT RELEASE')}</div>
      </div>
      <div class="hero-block">
        <h1>${escapeHtml(job.title)}</h1>
        ${job.accent ? `<div class="accent-line">${escapeHtml(job.accent)}</div>` : ''}
        <p class="subtitle">${escapeHtml(job.subtitle)}</p>
        <div class="kpis">${kpiCards}</div>
      </div>
      <div class="footer">
        <div class="footer-left">
          <span class="footer-domain">iteracompute.com</span>
          <span class="footer-dot">·</span>
          <span>huggingface.co/IteraCompute</span>
          <span class="footer-dot">·</span>
          <span>${escapeHtml(job.license || 'Apache-2.0')}</span>
        </div>
        ${orgIteraBotChip}
      </div>
    </div>
    <div class="rim"></div>
  </div>
</body>
</html>`;
}

async function main() {
  const jobsPath = process.argv[2];
  if (!jobsPath) {
    console.error('Usage: node scripts/render_hf_covers_playwright.mjs <jobs.json>');
    process.exit(1);
  }
  const jobs = JSON.parse(await fs.readFile(jobsPath, 'utf8'));
  const wordmarkDark = await toDataUri(
    path.join(repoRoot, 'assets', 'brand', 'iteracompute-wordmark-dark.svg'),
    'image/svg+xml'
  );
  const iterabotIcon = await toDataUri(
    path.join(repoRoot, 'assets', 'brand', 'iterabot-app-icon.svg'),
    'image/svg+xml'
  );

  const artCache = new Map();
  const browser = await chromium.launch({
    headless: true,
    ...(process.platform === 'win32' ? { channel: 'msedge' } : {}),
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1280, height: 640 },
      deviceScaleFactor: 1,
      reducedMotion: 'reduce',
    });
    await page.route('**/*', (route) => route.abort());

    for (const job of jobs) {
      let artUri = artCache.get(job.artPath);
      if (!artUri) {
        artUri = await toDataUri(job.artPath, 'image/jpeg');
        artCache.set(job.artPath, artUri);
      }
      const html = buildHtml(job, { wordmarkDark, iterabotIcon, artUri });
      await page.setContent(html, { waitUntil: 'load' });
      await page.evaluate(async () => {
        await document.fonts.ready;
        await Promise.all(Array.from(document.images, (img) => img.decode()));
      });
      await fs.mkdir(path.dirname(job.output), { recursive: true });
      await page.screenshot({ path: job.output, type: 'png', animations: 'disabled' });
    }
    console.log(`Rendered ${jobs.length} studio covers at 1280x640.`);
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exitCode = 1;
});
