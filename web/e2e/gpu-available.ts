import { chromium } from "playwright";
async function main() {
  const browser = await chromium.launch({ args: ["--enable-unsafe-webgpu", "--enable-features=WebGPU", "--use-angle=metal"] });
  const page = await browser.newPage();
  await page.goto("http://localhost:3000/");
  const r = await page.evaluate(async () => {
    if (!("gpu" in navigator)) return "no navigator.gpu";
    const a = await navigator.gpu.requestAdapter();
    return a ? `adapter ${a.info.vendor} ${a.info.architecture}` : "no adapter";
  });
  console.log(r);
  await browser.close();
}
main();
