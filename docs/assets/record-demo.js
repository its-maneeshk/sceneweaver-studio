// Run in the VS Code Integrated Browser Playwright session with `page` available.
const outputPath = "C:/Users/manee/.copilot/session-state/78bcdad5-a047-4dea-958b-a2b1c1db3ebd/sceneweaver-product-demo-final.webm";

await page.goto("http://127.0.0.1:8766/");
await page.waitForLoadState("domcontentloaded");

const viewport = await page.evaluate(() => ({
  width: innerWidth,
  height: innerHeight,
}));
const even = value => Math.max(2, Math.floor(value / 2) * 2);
const scale = Math.min(1, 1280 / viewport.width);
if (await page.evaluate(() => document.visibilityState !== "visible")) {
  throw new Error("The browser page must be visible before recording.");
}
await page.evaluate(value => {
  document.body.style.zoom = `${100 / value}%`;
}, scale);
await page.waitForTimeout(150);

await page.screencast.start({
  path: outputPath,
  size: {
    width: even(viewport.width * scale),
    height: even(viewport.height * scale),
  },
});

try {
  await page.screencast.showActions();
  await page.screencast.showChapter("01 · SceneWeaver");
  await page.waitForTimeout(1100);

  const create = page.getByRole("button", { name: "Create a Video" }).first();
  await create.hover();
  await page.waitForTimeout(250);
  await create.click();
  await page.waitForTimeout(300);

  await page.screencast.showChapter("02 · Script to scene plan");
  const script = page.locator("#script");
  await script.click();
  await script.press("Control+A");
  await script.pressSequentially(
    "TITLE: A Small Change\n\n[SHOT: sunlight on a seedling]\nA small idea takes root.\n\n[SHOT: a city garden]\nIt grows.",
    { delay: 8 },
  );
  await page.locator("#voice").selectOption("af_bella");
  await page.waitForTimeout(250);
  await page.locator("#provider").scrollIntoViewIfNeeded();
  await page.locator("#provider").selectOption("pollinations");
  await page.waitForTimeout(350);

  await page.screencast.showChapter("03 · Real storyboard preview");
  await page.getByRole("button", { name: "Preview storyboard" }).click();
  await page.waitForFunction(
    () => document.getElementById("status").textContent === "Storyboard ready",
    null,
    { timeout: 5000 },
  );
  const sceneCount = await page.locator(".scene").count();
  if (sceneCount !== 2) {
    throw new Error(`Expected two storyboard scenes; found ${sceneCount}.`);
  }
  await page.locator(".storyboard").scrollIntoViewIfNeeded();
  await page.waitForTimeout(1800);

  await page.screencast.showChapter("04 · Local and cloud-assisted");
  await page.getByRole("button", { name: "Home", exact: true }).click();
  await page.locator(".mode-grid").scrollIntoViewIfNeeded();
  await page.waitForTimeout(1800);

  await page.screencast.showChapter("05 · Open source");
  await page.getByRole("button", { name: "Open Source", exact: true }).click();
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.waitForTimeout(2200);
} finally {
  await page.screencast.stop();
}
