import { defineConfig } from "@playwright/test";

const port = Number(process.env.TITANTRAIN_TEST_PORT ?? 18735);
const baseURL = "http://127.0.0.1:" + port;
export default defineConfig({
  testDir: "./tests",
  workers: 1,
  timeout: 180000,
  expect: { timeout: 45000 },
  use: {
    baseURL,
    headless: true,
    channel: process.env.PLAYWRIGHT_CHANNEL || undefined,
    viewport: { width: 1440, height: 980 },
    screenshot: "only-on-failure",
    launchOptions: {
      args: [
        "--disable-gpu",
        "--disable-accelerated-2d-canvas",
        "--renderer-process-limit=2",
      ],
    },
  },
  webServer: {
    command: "python tests/server.py",
    url: baseURL + "/healthz",
    timeout: 300000,
    reuseExistingServer: false,
  },
});
