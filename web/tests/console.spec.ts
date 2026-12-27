import { expect, test } from "@playwright/test";

test("inspect real training output and export visible measurements", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/", { waitUntil: "domcontentloaded" });
  await expect(page.getByRole("heading", { name: "decoder-1m" })).toBeVisible();
  await expect(page.getByText("100.0%")).toBeVisible();
  await expect(page.locator("canvas")).toHaveCount(2);
  await page.evaluate(() => document.fonts.ready);
  if (process.env.TITANTRAIN_SCREENSHOTS)
    await page.screenshot({
      path: process.env.TITANTRAIN_SCREENSHOTS + "/console.png",
      animations: "disabled",
    });
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export CSV" }).click();
  expect((await download).suggestedFilename()).toBe("decoder-1m-metrics.csv");
  await page.getByRole("button", { name: "Topology" }).click();
  await expect(page.getByText("Rank placement")).toBeVisible();
  await page.getByRole("button", { name: /Checkpoints/ }).click();
  await expect(page.locator("tbody tr")).toHaveCount(2);
  await page.getByRole("button", { name: "Steps", exact: true }).click();
  await expect(page.locator("tbody tr")).toHaveCount(32);
  await page.getByPlaceholder("Find a run").fill("baseline");
  await page.getByRole("button", { name: /debug-baseline/ }).click();
  await expect(
    page.getByRole("heading", { name: "debug-baseline" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Pipeline simulator" }).click();
  await page
    .getByRole("combobox", { name: "Schedule", exact: true })
    .selectOption("interleaved");
  await expect(page.getByText("Stage activity")).toBeVisible();
  await expect(
    page.getByRole("combobox", { name: "Chunks per stage" }),
  ).toBeEnabled();
  await expect(page.locator(".timeline tbody tr")).toHaveCount(4);
  await expect(page.locator(".timeline tbody td.forward")).toHaveCount(64);
  if (process.env.TITANTRAIN_SCREENSHOTS)
    await page.screenshot({
      path: process.env.TITANTRAIN_SCREENSHOTS + "/simulator.png",
      animations: "disabled",
    });
  expect(errors).toEqual([]);
});

test("mobile layout keeps controls and charts reachable", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto("/", { waitUntil: "domcontentloaded" });
  await expect(page.getByRole("heading", { name: "decoder-1m" })).toBeVisible();
  await page.evaluate(() => document.fonts.ready);
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  if (process.env.TITANTRAIN_SCREENSHOTS)
    await page.screenshot({
      path: process.env.TITANTRAIN_SCREENSHOTS + "/mobile.png",
      animations: "disabled",
    });
  await page.getByRole("button", { name: "Toggle runs" }).click();
  await page.getByRole("button", { name: /decoder-swiglu/ }).click();
  await expect(
    page.getByRole("heading", { name: "decoder-swiglu" }),
  ).toBeVisible();
  await page.getByRole("button", { name: "Access token" }).click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).not.toBeVisible();
});
