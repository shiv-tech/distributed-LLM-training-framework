import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { expect, test, type Page } from "@playwright/test";

async function verifyPlotWidths(page: Page) {
  const plots = page.locator(".plot");
  await expect(plots).toHaveCount(2);
  await expect
    .poll(() =>
      plots.evaluateAll((nodes) =>
        nodes.every((node) => {
          const canvas = node.querySelector("canvas");
          return (
            !!canvas &&
            canvas.clientWidth > 0 &&
            Math.abs(canvas.clientWidth - node.clientWidth) <= 1
          );
        }),
      ),
    )
    .toBe(true);
}

test("read a standalone report and export worker data with the network disabled", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (err) => errors.push(err.message));
  page.on("request", (req) => {
    if (/^https?:/.test(req.url())) errors.push(req.url());
  });
  page.on("console", (msg) => {
    if (msg.type() === "error") errors.push(msg.text());
  });
  await page.context().setOffline(true);
  await page.goto(
    pathToFileURL(resolve("playwright-report/recordings.html")).href,
  );
  await expect(page.getByText("Offline report")).toBeVisible();
  await expect(page.getByRole("heading", { name: "decoder-1m" })).toBeVisible();
  await expect(
    page.getByRole("button", {
      name: /Launch run|Pipeline simulator|Access token|Refresh metrics/,
    }),
  ).toHaveCount(0);
  await verifyPlotWidths(page);
  await page.getByRole("button", { name: /Checkpoints/ }).click();
  await expect(page.locator("tbody tr")).toHaveCount(2);
  await page.getByRole("button", { name: "Steps", exact: true }).click();
  await expect(page.locator("tbody tr")).toHaveCount(32);
  await page.getByRole("button", { name: /decoder-swiglu/ }).click();
  await page.getByRole("button", { name: "Resources" }).click();
  await expect(page.getByText("Profiled regions")).toBeVisible();
  await page.getByRole("button", { name: /gloo/ }).click();
  await page.getByRole("button", { name: "Resources" }).click();
  await page.getByRole("combobox", { name: "Worker rank" }).selectOption("1");
  await expect(page.getByText("Rank 1 · Step 4")).toBeVisible();
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export CSV" }).click();
  const csv = await download;
  expect(csv.suggestedFilename()).toBe("gloo-rank-1-metrics.csv");
  const chunks = [];
  for await (const chunk of await csv.createReadStream()) chunks.push(chunk);
  const [header, ...rows] = Buffer.concat(chunks).toString().trim().split("\n");
  const index = header.split(",").indexOf("rank");
  expect(rows.map((line) => line.split(",")[index])).toEqual([
    "1",
    "1",
    "1",
    "1",
  ]);
  await page.setViewportSize({ width: 375, height: 812 });
  await verifyPlotWidths(page);
  await expect(page.locator(".brand")).not.toHaveCSS("font-size", "0px");
  await expect(page.getByText("Offline report")).toHaveCSS(
    "white-space",
    "nowrap",
  );
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(375);
  const licenses = page.waitForEvent("download");
  await page
    .getByRole("button", { name: "Download software licenses" })
    .click();
  const notices = [];
  for await (const chunk of await (await licenses).createReadStream())
    notices.push(chunk);
  expect(Buffer.concat(notices).toString()).toContain("echarts/NOTICE");
  expect(errors).toEqual([]);
});

test("inspect the published eight-worker and CUDA recordings offline", async ({
  page,
}) => {
  await page.context().setOffline(true);
  await page.goto(
    pathToFileURL(resolve("playwright-report/measured.html")).href +
      "#run/hybrid-cpu",
  );
  await expect(page.getByRole("heading", { name: "hybrid-cpu" })).toBeVisible();
  await expect(page.locator(".run-list button")).toHaveCount(6);
  await page.getByRole("button", { name: "Resources" }).click();
  const worker = page.getByRole("combobox", { name: "Worker rank" });
  await expect(worker.locator("option")).toHaveCount(8);
  await worker.selectOption("7");
  await expect(page.getByText("Rank 7 · Step 6")).toBeVisible();
  await expect(
    page.getByText("Buckets launched during backward"),
  ).toBeVisible();
  await expect(page.getByText("9 / 9", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: /gpu-profile/ }).click();
  await page.getByRole("button", { name: "Resources" }).click();
  await expect(
    page.getByRole("heading", { name: "GPU activity" }),
  ).toBeVisible();
  await expect(page.getByText("Compute kernels")).toBeVisible();
  await page.getByRole("button", { name: /Checkpoints/ }).click();
  await expect(
    page.getByText("No checkpoint metadata is included in this report."),
  ).toBeVisible();
});

test("the built console ships its third-party notices", async ({ request }) => {
  const licenses = await request.get("/THIRD_PARTY_LICENSES.md");
  const notices = await request.get("/NOTICE.txt");
  expect(licenses.ok() && notices.ok()).toBeTruthy();
  expect(await licenses.text()).toMatch(/react-dom/);
  expect(await notices.text()).toMatch(/SIL OPEN FONT LICENSE/i);
  expect(await notices.text()).toContain("echarts/NOTICE");
});

test("inspect real training output and export visible measurements", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.goto("/#run/decoder-1m", { waitUntil: "domcontentloaded" });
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
  await page.goto("/#run/decoder-1m", { waitUntil: "domcontentloaded" });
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

test("inspect a measured host profile without CUDA events", async ({
  page,
}) => {
  await page.goto("/#run/decoder-swiglu");
  await page.getByRole("button", { name: "Resources" }).click();
  await expect(page.getByText("Profiled regions")).toBeVisible();
  await expect(page.getByText("CPU operator time")).toBeVisible();
  await expect(page.locator(".profile-row")).toHaveCount(5);
  await page.setViewportSize({ width: 390, height: 844 });
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
});

if (process.env.TITANTRAIN_TEST_GPU_PROFILE) {
  test("inspect device activity captured on CUDA", async ({ page }) => {
    await page.goto("/#run/gpu-profile");
    await page.getByRole("button", { name: "Resources" }).click();
    await expect(
      page.getByRole("heading", { name: "GPU activity" }),
    ).toBeVisible();
    await expect(page.getByText("NCCL overlap with compute")).toBeVisible();
    await expect(page.getByText("Compute kernels")).toBeVisible();
    await expect(
      page.getByRole("img", { name: "Step time by training step" }),
    ).toBeVisible();
    await expect(page.locator(".profile-row")).toHaveCount(5);
    if (process.env.TITANTRAIN_SCREENSHOTS) {
      await page.evaluate(() => document.fonts.ready);
      await page.screenshot({
        path: process.env.TITANTRAIN_SCREENSHOTS + "/profile.png",
        fullPage: true,
        animations: "disabled",
      });
    }
  });
}

if (process.env.TITANTRAIN_TEST_GRAPH) {
  test("show actual CUDA Graph microbatch counts", async ({ page }) => {
    await page.goto("/#run/graph");
    await page.getByRole("button", { name: "Resources" }).click();
    await expect(page.getByText("Rank 0 · Step 6")).toBeVisible();
    await expect(
      page.locator("dt", { hasText: "Microbatches replayed" }).locator("+ dd"),
    ).toHaveText("1 / 1");
  });
}

test("select a distributed worker and inspect its real counters", async ({
  page,
}) => {
  await page.route("**/api/runs/gloo/metrics?*", async (route) => {
    const response = await route.fetch();
    const rows = await response.json();
    // Extra callback fields must not turn into CSV columns or line breaks.
    for (const row of rows) {
      row.note = "comment,\nnext line";
      row["=A1"] = row.step;
      row.detail = ["one", "two"];
      row.annotation = row.step === 1 ? null : "=A1";
    }
    await route.fulfill({ response, json: rows });
  });
  await page.goto("/#run/gloo");
  await page.getByRole("button", { name: "Resources" }).click();
  const picker = page.getByRole("combobox", { name: "Worker rank" });
  await expect(picker).toHaveValue("0");
  await picker.selectOption("1");
  await expect(page.getByText("Rank 1 · Step 4")).toBeVisible();
  await expect(page.getByText("No GPU metrics")).toBeVisible();
  await expect(page.getByText("Communication payload")).toBeVisible();
  await expect(
    page.getByRole("img", { name: "Communication by training step" }),
  ).toBeVisible();
  await expect(page.locator("canvas")).toHaveCount(2);
  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Export CSV" }).click();
  const file = await download;
  expect(file.suggestedFilename()).toBe("gloo-rank-1-metrics.csv");
  const chunks = [];
  for await (const part of await file.createReadStream()) chunks.push(part);
  const [header, ...data] = Buffer.concat(chunks).toString().trim().split("\n");
  const index = header.split(",").indexOf("rank");
  expect(header.split(",")).toContain("annotation");
  expect(header).not.toMatch(/note|=A1|detail/);
  expect(data.join("")).not.toContain("=A1");
  expect(
    data.every((line) => line.split(",").length === header.split(",").length),
  ).toBeTruthy();
  expect(index).toBeGreaterThanOrEqual(0);
  expect(data).toHaveLength(4);
  expect(data.every((line) => line.split(",")[index] === "1")).toBeTruthy();
  if (process.env.TITANTRAIN_SCREENSHOTS)
    await page.screenshot({
      path: process.env.TITANTRAIN_SCREENSHOTS + "/resources.png",
      animations: "disabled",
    });
  await page.setViewportSize({ width: 390, height: 844 });
  expect(
    await page.evaluate(() => document.documentElement.scrollWidth),
  ).toBeLessThanOrEqual(390);
  await verifyPlotWidths(page);
  await page.getByRole("button", { name: "Toggle runs" }).click();
  await page.getByRole("button", { name: /debug-baseline/ }).click();
  await expect(picker).toHaveCount(0);
  await expect(page.getByText("100.0%")).toBeVisible();
});
