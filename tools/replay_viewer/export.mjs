#!/usr/bin/env node
// Export a replay (or two side by side) to MP4 or PNG frames, frame-exact.
//
//   node tools/replay_viewer/export.mjs --a research_log/replays/A.json [--b B.json] \
//        [--format landscape|vertical] [--from 0] [--to <last turn>] [--tps 4] [--fps 30] \
//        [--scale 1.5] [--hold 1.5] [--out replay.mp4 | --frames dir/]
//
// It draws with the same renderAt() as index.html, on a fixed game clock:
// frame i shows game time  from + i * tps / fps.  No real-time playback, so a
// slow machine gives the same frames as a fast one.
//
// Layouts: landscape 1920x1080 (two replays side by side), vertical 1080x1920
// (two replays stacked). --scale enlarges text and board for phone screens:
// the viewer lays out at (width / scale) and draws scaled up.
//
// Needs Playwright with Chromium (`npm i -D playwright && npx playwright install chromium`)
// and ffmpeg on PATH for MP4 output.
import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";
import { fileURLToPath, pathToFileURL } from "node:url";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const here = path.dirname(fileURLToPath(import.meta.url));

const args = process.argv.slice(2);
const opt = (n, d) => {
  const i = args.indexOf(n);
  if (i === -1) return d;
  const v = args[i + 1];
  return v === undefined || v.startsWith("--") ? true : v;
};
const a = opt("--a");
if (!a || a === true) {
  console.error(fs.readFileSync(fileURLToPath(import.meta.url), "utf8").split("\n").slice(1, 18).map((l) => l.replace(/^\/\/ ?/, "")).join("\n"));
  process.exit(1);
}
const files = [a, opt("--b")].filter((f) => f && f !== true);
const format = opt("--format", "landscape");
const [W, H] = format === "vertical" ? [1080, 1920] : [1920, 1080];
const fps = Number(opt("--fps", 30));
const tps = Number(opt("--tps", 4));
const scale = Number(opt("--scale", format === "vertical" ? 1.5 : files.length === 1 ? 1.25 : 1));
const hold = Number(opt("--hold", 1.5));
const framesDir = opt("--frames");
const out = path.resolve(opt("--out", "replay.mp4"));

const reps = files.map((f) => JSON.parse(fs.readFileSync(f, "utf8")));
const lastT = Math.max(...reps.map((r) => r.frames[r.frames.length - 1].t));
const from = Number(opt("--from", 0));
const to = Math.min(Number(opt("--to", lastT)), lastT);
if (!(to > from)) throw new Error(`--to (${to}) must be after --from (${from})`);
const moving = Math.ceil(((to - from) / tps) * fps) + 1;
const total = moving + Math.round(hold * fps);

let chromium;
try {
  ({ chromium } = require("playwright"));
} catch {
  console.error("Playwright not found. Install it: npm i -D playwright && npx playwright install chromium");
  process.exit(1);
}
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 800, height: 600 } });
await page.goto(pathToFileURL(path.join(here, "index.html")).href);
await page.evaluate(
  ({ reps, W, H, scale, format }) => {
    const c = document.createElement("canvas");
    c.width = W; c.height = H; c.id = "export";
    document.body.appendChild(c);
    const ctx = c.getContext("2d");
    const prepared = reps.map(window.prepareReplay);
    const bg = getComputedStyle(document.documentElement).getPropertyValue("--bg").trim();
    const line = getComputedStyle(document.documentElement).getPropertyValue("--line").trim();
    const lw = W / scale, lh = H / scale, n = prepared.length;
    window.__drawExport = (T) => {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.fillStyle = bg; ctx.fillRect(0, 0, W, H);
      ctx.setTransform(scale, 0, 0, scale, 0, 0);
      prepared.forEach((r, i) => {
        if (format === "vertical") {
          const h = lh / n;
          if (i) { ctx.fillStyle = line; ctx.fillRect(16, i * h - 1, lw - 32, 2); }
          window.renderAt(ctx, r, T, 0, i * h, lw, h);
        } else {
          const w = lw / n;
          if (i) { ctx.fillStyle = line; ctx.fillRect(i * w - 1, 16, 2, lh - 32); }
          window.renderAt(ctx, r, T, i * w, 0, w, lh);
        }
      });
      return c.toDataURL("image/png");
    };
  },
  { reps, W, H, scale, format }
);

let ff = null;
if (framesDir && framesDir !== true) fs.mkdirSync(framesDir, { recursive: true });
else {
  ff = spawn("ffmpeg", ["-y", "-v", "error", "-f", "image2pipe", "-framerate", String(fps), "-i", "-",
    "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out],
    { stdio: ["pipe", "inherit", "inherit"] });
}
const write = (buf) => new Promise((res) => (ff.stdin.write(buf) ? res() : ff.stdin.once("drain", res)));

for (let i = 0; i < total; i++) {
  const T = Math.min(to, from + (i * tps) / fps);
  const url = await page.evaluate((T) => window.__drawExport(T), T);
  const buf = Buffer.from(url.split(",")[1], "base64");
  if (ff) await write(buf);
  else fs.writeFileSync(path.join(framesDir, `frame_${String(i).padStart(5, "0")}.png`), buf);
  if (i % 60 === 0) process.stdout.write(`\rframe ${i + 1}/${total}  turn ${T.toFixed(2)}`);
}
await browser.close();
if (ff) {
  ff.stdin.end();
  await new Promise((res, rej) => ff.on("close", (code) => (code ? rej(new Error(`ffmpeg exit ${code}`)) : res())));
}
console.log(`\nwrote ${ff ? out : framesDir}: ${total} frames, ${(total / fps).toFixed(1)} s, turns ${from}-${to} at ${tps}/s, ${W}x${H}`);
