import { defineConfig, devices } from "@playwright/test";

const baseURL = process.env.E2E_BASE_URL ?? "http://127.0.0.1:5173";
const chromiumExecutable = process.env.E2E_CHROMIUM_EXECUTABLE?.trim();

export default defineConfig({
  testDir: "./e2e",
  fullyParallel: true,
  forbidOnly: Boolean(process.env.CI),
  retries: process.env.CI ? 2 : 0,
  workers: process.env.CI ? 2 : undefined,
  reporter: process.env.CI
    ? [["line"], ["html", { open: "never" }]]
    : [["list"], ["html", { open: "never" }]],
  use: {
    baseURL,
    contextOptions: { reducedMotion: "reduce" },
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
    // Recording also needs Playwright's separately downloaded FFmpeg binary.
    video: chromiumExecutable ? "off" : "retain-on-failure",
  },
  projects: [
    {
      name: "chromium",
      use: {
        ...devices["Desktop Chrome"],
        // Keep the bundled browser in CI; a restricted/dev machine can opt
        // into its own executable without changing the npm dependency graph.
        ...(chromiumExecutable
          ? { launchOptions: { executablePath: chromiumExecutable } }
          : { channel: "chromium" as const }),
      },
    },
  ],
});
