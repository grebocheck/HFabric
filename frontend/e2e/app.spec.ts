import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page } from "@playwright/test";
import { openTool, workspaceTools } from "./support/workspaceNavigation";

import { installApiStub } from "./support/apiStub";

async function expectNoSeriousAxeViolations(page: Page, include?: string) {
  let builder = new AxeBuilder({ page }).withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"]);
  if (include) builder = builder.include(include);
  const results = await builder.analyze();
  const violations = results.violations
    .filter(({ impact }) => impact === "serious" || impact === "critical")
    .map(({ id, impact, help, nodes }) => ({
      id,
      impact,
      help,
      nodes: nodes.map(({ target, html, failureSummary }) => ({
        target,
        html,
        failureSummary,
      })),
    }));
  expect(violations, JSON.stringify(violations, null, 2)).toEqual([]);
}

test("first-run welcome is accessible and persists its dismissal", async ({ page }) => {
  await installApiStub(page);
  await page.goto("/");

  const welcome = page.getByRole("dialog", { name: "Welcome to HFabric" });
  await expect(welcome).toBeVisible();
  await expect(welcome.getByText("Images", { exact: true })).toBeVisible();
  await expect(welcome.getByText("LLM", { exact: true })).toBeVisible();
  await expectNoSeriousAxeViolations(page, "[role=dialog]");

  await welcome.getByRole("button", { name: "Get started" }).click();
  await expect(welcome).toBeHidden();
  await expect.poll(() => page.evaluate(() => window.localStorage.getItem("hfabric.welcome.seen"))).toBe("1");

  await page.reload();
  await expect(page.getByRole("dialog", { name: "Welcome to HFabric" })).toBeHidden();
});

test("workspace tabs select and label the active panel", async ({ page }) => {
  await installApiStub(page, { welcomeSeen: true });
  await page.goto("/");

  const workspaceTabs = page.getByRole("tablist", { name: "Workspaces" });
  const images = workspaceTabs.getByRole("tab", { name: "Images", exact: true });
  await expect(images).toHaveAttribute("aria-selected", "true");
  await expect(page.locator("#workspace-panel-images")).toHaveAttribute(
    "aria-labelledby",
    "workspace-tab-images",
  );

  const history = workspaceTabs.getByRole("tab", { name: "History" });
  await history.click();
  await expect(history).toHaveAttribute("aria-selected", "true");
  await expect(page.locator("#workspace-panel-history")).toBeVisible();

  await openTool(page, "Notes");
  const notes = workspaceTools(page);
  await expect(notes).toHaveAccessibleName("Tools: Notes");
  await expect(page.getByRole("region", { name: "Notes", exact: true })).toBeVisible();
  await expect(page.getByRole("heading", { name: "Notes" })).toBeVisible();
  await expectNoSeriousAxeViolations(page);

  const themeButton = page.getByTitle("Cycle theme");
  for (const [theme, accent] of [
    ["dim", "rgb(15, 118, 110)"],
    ["light", "rgb(49, 95, 206)"],
  ] as const) {
    await themeButton.click();
    await expect(page.locator("html")).toHaveAttribute("data-theme", theme);
    await expect
      .poll(() => notes.evaluate((element) => window.getComputedStyle(element).backgroundColor))
      .toBe(accent);
    await expectNoSeriousAxeViolations(page);
  }
});

test("token-required posture locks the UI and authenticates after unlock", async ({ page }) => {
  const observed = await installApiStub(page, {
    tokenRequired: true,
    welcomeSeen: true,
  });
  await page.goto("/");

  const lock = page.getByRole("dialog", { name: "API token required" });
  await expect(lock).toBeVisible();
  const unlock = lock.getByRole("button", { name: "Unlock" });
  await expect(unlock).toBeDisabled();

  await lock.getByLabel("API token").fill("test-token");
  await expect(unlock).toBeEnabled();
  await unlock.click();
  await expect(lock).toBeHidden();
  await expect
    .poll(() => page.evaluate(() => window.localStorage.getItem("hfabric.apiToken")))
    .toBe("test-token");
  await expect
    .poll(() => observed.some(({ authorization }) => authorization === "Bearer test-token"))
    .toBe(true);
});

test("welcome and workspace do not overflow a narrow mobile viewport", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 720 });
  await installApiStub(page);
  await page.goto("/");

  const welcome = page.getByRole("dialog", { name: "Welcome to HFabric" });
  await expect(welcome).toBeVisible();
  await expect
    .poll(() =>
      page.evaluate(() => ({
        documentWidth: document.documentElement.scrollWidth,
        viewportWidth: window.innerWidth,
      })),
    )
    .toEqual({ documentWidth: 320, viewportWidth: 320 });

  await welcome.getByRole("button", { name: "Get started" }).click();
  const workspaces = page.getByRole("tablist", { name: "Workspaces" });
  await workspaces.getByRole("tab", { name: "History" }).click();
  await expect(page.locator("#workspace-panel-history")).toBeVisible();
  await expect
    .poll(() =>
      page.evaluate(() => ({
        documentWidth: document.documentElement.scrollWidth,
        viewportWidth: window.innerWidth,
      })),
    )
    .toEqual({ documentWidth: 320, viewportWidth: 320 });
});

test("canonical responsive widths remain free of horizontal overflow", async ({ page }) => {
  await installApiStub(page, { welcomeSeen: true });

  for (const width of [360, 390, 768, 1024, 1440]) {
    await page.setViewportSize({ width, height: width < 768 ? 720 : 900 });
    await page.goto("/");
    await expect(page.getByRole("tablist", { name: "Workspaces" })).toBeVisible();
    await expect
      .poll(() =>
        page.evaluate(() => ({
          documentWidth: document.documentElement.scrollWidth,
          viewportWidth: window.innerWidth,
        })),
      )
      .toEqual({ documentWidth: width, viewportWidth: width });
  }
});

test("images workspace queues a job and keeps result/history in sync", async ({ page }) => {
  const imageModel = {
    id: "sdxl-e2e",
    name: "SDXL E2E",
    family: "sdxl",
    job_type: "image",
    size_bytes: 1_000_000,
    loaded: false,
    available: true,
    compatibility_warnings: [],
  };
  const image = {
    id: "image-e2e",
    job_id: "job-done",
    family: "sdxl",
    params: { prompt: "E2E generated result", steps: 20, guidance: 4 },
    created_at: "2026-07-23T10:00:00Z",
    url: "/api/images/image-e2e/file",
    thumb_url: "/api/images/image-e2e/thumb",
    width: 768,
    height: 768,
    seed: 42,
    tags: [],
  };
  const queuedJob = {
    id: "job-queued",
    type: "image",
    status: "queued",
    priority: 1,
    model_id: imageModel.id,
    params: { prompt: "queued from e2e" },
    progress: 0,
    created_at: "2026-07-23T10:01:00Z",
  };
  const observed = await installApiStub(page, {
    welcomeSeen: true,
    routes: {
      "/api/models": { body: [imageModel] },
      "/api/images": { body: [image] },
      "/api/jobs": { body: [queuedJob] },
      "POST /api/jobs": { body: [queuedJob] },
      "/api/jobs/plan": {
        body: {
          queued: 1,
          swaps: 0,
          current_model: null,
          steps: [{ model_id: "sdxl-e2e", model: "SDXL E2E", type: "image", count: 1 }],
        },
      },
    },
  });
  await page.goto("/");

  await expect(page.getByText("E2E generated result", { exact: true })).toBeVisible();
  await expect(page.getByText("1 queued", { exact: true })).toBeVisible();
  await page.locator("#image-prompt").fill("new e2e image");
  await page.getByRole("button", { name: "Queue generation" }).click();
  await expect
    .poll(() => observed.some(({ method, path }) => method === "POST" && path === "/api/jobs"))
    .toBe(true);

  await page.getByRole("tablist", { name: "Workspaces" }).getByRole("tab", { name: "History" }).click();
  await expect(page.getByRole("button", { name: "E2E generated result" })).toBeVisible();
});

test("settings load failure is visible and retryable", async ({ page }) => {
  const observed = await installApiStub(page, {
    welcomeSeen: true,
    routes: {
      "/api/settings": { status: 503, body: { detail: "settings unavailable" } },
      "/api/settings/overrides": { status: 503, body: { detail: "settings unavailable" } },
    },
  });
  await page.goto("/");
  await openTool(page, "Settings");

  await expect(page.getByText(/settings unavailable/i).first()).toBeVisible();
  const before = observed.filter(({ path }) => path === "/api/settings").length;
  await page.getByRole("button", { name: "Refresh" }).click();
  await expect
    .poll(() => observed.filter(({ path }) => path === "/api/settings").length)
    .toBeGreaterThan(before);
});

test("an in-use model cannot be deleted from the manager", async ({ page }) => {
  const observed = await installApiStub(page, {
    welcomeSeen: true,
    routes: {
      "/api/models/installed": {
        body: {
          items: [
            {
              kind: "image",
              kind_label: "Image",
              name: "Resident SDXL",
              path: "image/resident.safetensors",
              size_bytes: 1024,
              is_dir: false,
              in_use: true,
            },
          ],
          kinds: { image: "Image" },
          total_used_bytes: 1024,
          disk: { free_mb: 4096, models_root: "models" },
        },
      },
    },
  });
  await page.goto("/");
  await page.getByRole("tablist", { name: "Workspaces" }).getByRole("tab", { name: "Models" }).click();

  await expect(page.getByText("Resident SDXL")).toBeVisible();
  const remove = page.getByRole("button", { name: "Delete" });
  await expect(remove).toBeDisabled();
  await expect(remove).toHaveAttribute("title", /Free GPU first/);
  expect(observed.some(({ method, path }) => method === "DELETE" && path === "/api/models/installed")).toBe(
    false,
  );
});

test("voice keeps tuning drafts through bypass and routing updates while live stays gated", async ({ page }) => {
  const voiceStatus = {
    engine: "native-rvc",
    stub: true,
    ready: false,
    assets: [
      {
        name: "content_vec",
        path: null,
        found: false,
        source: null,
        optional: false,
      },
    ],
    asset_download: null,
    models: [],
    audio_devices: { inputs: [], outputs: [] },
    device: "cpu",
    settings: {
      pitch: 0,
      speaker_id: 0,
      index_ratio: 0.55,
      protect: 0.5,
      noise_scale: 0.66,
      f0_smoothing: 0,
      f0_detector: "fcpe",
      input_highpass_hz: 80,
      input_gate_db: -90,
      input_formant: 0,
      input_denoise: "off",
      input_denoise_mix: 0.75,
      silence_threshold_db: -72,
      silence_hold_ms: 250,
      server_input_device_id: null,
      server_output_device_id: null,
      server_monitor_device_id: null,
      server_input_gain: 1,
      server_output_gain: 1,
      server_monitor_gain: 1,
      server_audio_sample_rate: 48000,
      server_read_chunk_size: 133,
      cross_fade_overlap_size: 0.05,
      extra_convert_size: 2,
      pass_through: false,
    },
    loaded_model: null,
    live: false,
    session_config: null,
    session_error: null,
    recording: { active: false, duration_s: 0, samples: 0, sample_rate: null },
    metrics: {
      input_vu: 0,
      output_vu: 0,
      output_peak: 0,
      output_peak_dbfs: null,
      limiter_reduction_db: 0,
      timings_ms: {},
      total_ms: null,
      total_p95_ms: null,
      chunk_ms: null,
      latency_headroom_ms: null,
      latency_warning: null,
      provider_health: {},
      overruns: 0,
      underruns: 0,
      squelched: true,
    },
  };
  await installApiStub(page, {
    welcomeSeen: true,
    routes: {
      "/api/voice/engine/status": { body: voiceStatus },
      "/api/voice/engine/presets": { body: [] },
    },
  });
  const patches: Record<string, unknown>[] = [];
  await page.route("**/api/voice/engine/settings", async (route) => {
    const patch = route.request().postDataJSON() as Record<string, unknown>;
    patches.push(patch);
    Object.assign(voiceStatus.settings, patch);
    await route.fulfill({ json: voiceStatus });
  });
  await page.goto("/");
  await openTool(page, "Voice");

  await expect(page.getByRole("button", { name: "Start Live" })).toBeDisabled();
  await expect(page.getByRole("button", { name: /Download voice assets/ })).toBeVisible();
  await expect(page.getByText("Shared voice assets needed")).toBeVisible();

  await page.getByRole("button", { name: "+7 st", exact: true }).click();
  await expect(page.getByRole("button", { name: "Apply Changes", exact: true })).toBeVisible();
  await page.getByRole("switch", { name: "Bypass voice conversion" }).click();
  await expect(page.getByRole("switch", { name: "Bypass voice conversion" })).toBeChecked();
  await page.getByRole("button", { name: "Refresh", exact: true }).click();
  await expect(page.getByText("unsaved tuning", { exact: true })).toBeVisible();

  await page.getByRole("combobox", { name: "Voice sample rate" }).click();
  await page.getByRole("option", { name: "44100 Hz", exact: true }).click();
  await expect.poll(() => patches.some((patch) => patch.server_audio_sample_rate === 44100)).toBe(true);
  await expect(page.getByText("unsaved tuning", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Apply Changes", exact: true }).click();
  await expect.poll(() => patches.some((patch) => patch.pitch === 7)).toBe(true);
  await expect(page.getByText("unsaved tuning", { exact: true })).toHaveCount(0);
});

test("WebSocket reconnect reconciles an authoritative REST snapshot", async ({ page }) => {
  const observed = await installApiStub(page, { welcomeSeen: true, fakeWebSocket: true });
  await page.goto("/");
  await expect(page.locator("output[title^='Synced']")).toBeVisible();
  const before = observed.filter(({ path }) => path === "/api/jobs").length;

  await page.evaluate(() => {
    (window as typeof window & { __closeHfabricSocket?: () => void }).__closeHfabricSocket?.();
  });
  await expect(page.locator("output[title='Reconnecting']")).toBeVisible();
  await expect
    .poll(() => observed.filter(({ path }) => path === "/api/jobs").length, { timeout: 5_000 })
    .toBeGreaterThan(before);
  await expect(page.locator("output[title^='Synced']")).toBeVisible();
});

test("notes save on workspace navigation before the autosave delay", async ({ page }) => {
  let note = { id: "note-e2e", title: "Durable note", content: "original", created_at: "2026-11-15T12:00:00Z", updated_at: "2026-11-15T12:00:00Z" };
  await installApiStub(page, { welcomeSeen: true, fakeWebSocket: true });
  await page.route("**/api/notes", (route) => route.fulfill({ json: [note] }));
  await page.route("**/api/notes/note-e2e", (route) => {
    note = { ...note, ...route.request().postDataJSON(), updated_at: "2026-11-15T12:01:00Z" };
    return route.fulfill({ json: note });
  });
  await page.goto("/");
  const tabs = page.getByRole("tablist", { name: "Workspaces" });
  await openTool(page, "Notes");
  const editor = page.getByPlaceholder("Scratch here...");
  await expect(editor).toHaveValue("original");
  await editor.fill("Keep this draft across navigation");
  await tabs.getByRole("tab", { name: "History", exact: true }).click();
  await expect.poll(() => note.content).toBe("Keep this draft across navigation");
  await openTool(page, "Notes");
  await expect(editor).toHaveValue("Keep this draft across navigation");
});

test("chat shares the app socket and restores a reply completed while disconnected", async ({ page }) => {
  const conversation = { id: "chat-e2e", title: "Recovery chat", model_id: "llm-e2e", system: null, params: {}, created_at: "2026-11-15T12:00:00Z", updated_at: "2026-11-15T12:00:00Z" };
  const userMessage = { id: "user-e2e", role: "user", content: "Hello", attachments: [] };
  let sent = false;
  let finished = false;
  const assistant = () => ({ id: "assistant-e2e", role: "assistant", content: finished ? "Recovered browser reply" : "", job_id: finished ? null : "chat-job", attachments: [] });
  await installApiStub(page, { welcomeSeen: true, fakeWebSocket: true, routes: {
    "/api/models": { body: [{ id: "llm-e2e", name: "LLM E2E", family: "gguf", job_type: "llm", size_bytes: 1, loaded: false, available: true }] },
    "/api/chat/conversations": { body: [conversation] },
    "/api/llm/config": { body: { ctx: 8192, ngl: 0, backend: "default", backends: [{ id: "default", label: "Default", available: true, context_types: ["f16"] }], context_type: "f16", context_types: [{ id: "f16", label: "F16" }], defaults: { temperature: 0.8, max_tokens: 4096 }, loaded: false, stub: true } },
    "/api/llm/server": { body: { enabled: false, available: false, loaded: false, pinned: false } },
  } });
  await page.route("**/api/chat/conversations/chat-e2e", (route) => route.fulfill({ json: { ...conversation, messages: sent ? [userMessage, assistant()] : [] } }));
  await page.route("**/api/chat/conversations/chat-e2e/messages", (route) => {
    sent = true;
    return route.fulfill({ json: { job_id: "chat-job", conversation, user_message: userMessage, assistant_message: assistant() } });
  });
  await page.route("**/api/jobs/chat-job", (route) => route.fulfill({ json: { id: "chat-job", status: finished ? "done" : "running", result: {} } }));
  await page.goto("/");
  await page.getByRole("tablist", { name: "Workspaces" }).getByRole("tab", { name: "Chat", exact: true }).click();
  await expect(page.getByText("Recovery chat", { exact: true })).toBeVisible();
  const input = page.getByPlaceholder(/Message/);
  await expect(input).toBeEnabled();
  await input.fill("Hello");
  await page.getByRole("button", { name: "Send", exact: true }).click();
  await expect(page.getByRole("button", { name: "Stop", exact: true })).toBeVisible();
  await expect.poll(() => page.evaluate(() => (window as typeof window & { __hfabricSocketCount: () => number }).__hfabricSocketCount())).toBe(1);
  await page.evaluate(() => (window as typeof window & { __emitHfabricEvent: (value: unknown) => void }).__emitHfabricEvent({ type: "llm.token", job_id: "chat-job", token: "Partial browser reply", ts: 1 }));
  await expect(page.getByText("Partial browser reply", { exact: true })).toBeVisible();
  finished = true;
  await page.evaluate(() => (window as typeof window & { __closeHfabricSocket: () => void }).__closeHfabricSocket());
  await expect(page.getByText("Recovered browser reply", { exact: true })).toBeVisible();
  await expect(page.getByRole("button", { name: "Stop", exact: true })).toBeHidden();
});

test("chat recovers malformed defaults and keeps sampling scoped to the selected conversation", async ({ page }) => {
  const conversations = [
    { id: "seeded", title: "Seeded chat", model_id: "llm-e2e", system: null, params: { seed: 41, top_p: 0.9 }, created_at: "2026-11-16T08:00:00Z", updated_at: "2026-11-16T08:00:00Z" },
    { id: "plain", title: "Plain chat", model_id: "llm-e2e", system: null, params: {}, created_at: "2026-11-16T08:00:00Z", updated_at: "2026-11-16T08:00:00Z" },
  ];
  await installApiStub(page, { welcomeSeen: true, fakeWebSocket: true, routes: {
    "/api/models": { body: [{ id: "llm-e2e", name: "LLM E2E", family: "gguf", job_type: "llm", size_bytes: 1, loaded: false, available: true }] },
    "/api/chat/conversations": { body: conversations },
    "/api/llm/config": { body: { ctx: 8192, backend: "default", backends: [], context_type: "f16", context_types: [], loaded: false, stub: true } },
    "/api/llm/server": { body: { enabled: false, available: false, loaded: false, pinned: false } },
    "/api/jobs/chat-job": { body: { id: "chat-job", status: "running", result: {} } },
  } });
  await page.addInitScript(() => localStorage.setItem("hfabric.chat.defaults", "null"));
  await page.route(/\/api\/chat\/conversations\/(seeded|plain)$/, (route) => {
    const id = new URL(route.request().url()).pathname.split("/").at(-1);
    return route.fulfill({ json: { ...conversations.find((conversation) => conversation.id === id), messages: [] } });
  });
  let submitted: Record<string, unknown> | null = null;
  await page.route("**/api/chat/conversations/plain/messages", (route) => {
    submitted = route.request().postDataJSON() as Record<string, unknown>;
    return route.fulfill({ json: {
      job_id: "chat-job", conversation: conversations[1],
      user_message: { id: "user", role: "user", content: "Hello", attachments: [] },
      assistant_message: { id: "assistant", role: "assistant", content: "", job_id: "chat-job", attachments: [] },
    } });
  });
  await page.goto("/");
  await page.getByRole("tablist", { name: "Workspaces" }).getByRole("tab", { name: "Chat", exact: true }).click();
  await page.getByRole("button", { name: "Advanced sampling" }).click();
  await expect(page.getByLabel("seed", { exact: true })).toHaveValue("41");
  await page.getByText("Plain chat", { exact: true }).click();
  await expect(page.getByLabel("seed", { exact: true })).toHaveValue("");
  await expect(page.getByLabel("top_p", { exact: true })).toHaveValue("");
  await page.getByLabel("seed", { exact: true }).fill("0");
  await page.getByPlaceholder(/Message/).fill("Hello");
  await page.getByRole("button", { name: "Send", exact: true }).click();
  await expect.poll(() => submitted?.seed).toBe(0);
  expect(submitted).not.toHaveProperty("top_p");
});

test("narrow workspace navigation reveals restored and keyboard-selected tabs", async ({ page }) => {
  await page.setViewportSize({ width: 320, height: 844 });
  await installApiStub(page, { welcomeSeen: true });
  await page.goto("/");

  const strip = page.getByRole("tablist", { name: "Workspaces" });
  const images = strip.getByRole("tab", { name: "Images", exact: true });
  const models = strip.getByRole("tab", { name: "Models", exact: true });
  const scrollLeft = page.getByRole("button", { name: "Scroll workspaces left" });
  const scrollRight = page.getByRole("button", { name: "Scroll workspaces right" });

  await expect(scrollLeft).toBeDisabled();
  await scrollRight.click();
  await expect(scrollLeft).toBeEnabled();
  await expect(images).toHaveAttribute("aria-selected", "true");

  await images.focus();
  await page.keyboard.press("End");
  await expect(models).toBeFocused();
  await expect(models).toHaveAttribute("aria-selected", "true");
  await expect(models).toBeInViewport({ ratio: 0.99 });
  await expect(scrollRight).toBeDisabled();

  await page.reload();
  await expect(models).toHaveAttribute("aria-selected", "true");
  await expect(models).toBeInViewport({ ratio: 0.99 });
  await expect(scrollRight).toBeDisabled();

  await models.focus();
  await page.keyboard.press("Home");
  await expect(images).toBeFocused();
  await expect(images).toBeInViewport({ ratio: 0.99 });
  await expect(scrollLeft).toBeDisabled();

  await page.setViewportSize({ width: 1800, height: 900 });
  await expect(scrollLeft).toBeHidden();
  await expect(scrollRight).toBeHidden();
});


test("queue plan explains blocked work on reload and refreshes when the GPU is released", async ({ page }) => {
  await installApiStub(page, { welcomeSeen: true, fakeWebSocket: true, routes: {
    "/api/capabilities": { status: 503, body: { detail: "Capability probe unavailable" } },
    "/api/images/stats": { body: { today: 0, total: 0, by_model: [] } },
    "/api/models/profiles": { body: [] },
    "/api/settings": { body: { stub_mode: true, counts: {}, acceleration: {}, memory: {} } },
    "/api/voice/engine/status": { body: { metrics: { provider_health: {} } } },
  } });
  let paused = true;
  await page.route("**/api/jobs/plan", (route) => route.fulfill({ json: {
    queued: 2,
    blocked: paused ? 2 : 0,
    blocked_reason: paused ? "voice_lane" : null,
    swaps: 0,
    current_model: null,
    steps: paused ? [] : [{ model_id: "studio", model: "Studio model", type: "image", count: 2 }],
  } }));
  await page.goto("/");
  await openTool(page, "System");
  const plan = page.getByRole("region", { name: "Queue plan" });
  await expect(plan.getByRole("status")).toContainText("2 jobs waiting. A voice operation is using the GPU.");
  await expect(plan.getByText("Studio model")).toHaveCount(0);

  await page.reload();
  await expect(plan.getByRole("status")).toBeVisible();
  // The websocket events invalidate the snapshot even if the queue hasn't changed.
  const emitGpu = (lanes: { id: string; label: string }[]) => page.evaluate((value) =>
    (window as typeof window & { __emitHfabricEvent: (event: unknown) => void }).__emitHfabricEvent(value),
    { type: "gpu.status", lanes, ts: Date.now() },
  );
  await expect.poll(() => page.evaluate(() =>
    (window as typeof window & { __hfabricSocketCount: () => number }).__hfabricSocketCount(),
  )).toBe(1);
  await Promise.all([
    page.waitForResponse("**/api/jobs/plan"),
    emitGpu([{ id: "voice", label: "Live Voice" }]),
  ]);
  await expect(plan.getByRole("status")).toBeVisible();
  paused = false;
  await emitGpu([]);
  await expect(plan.getByText("Studio model")).toBeVisible();
  await expect(plan.getByRole("status")).toHaveCount(0);
});

test("Tools keeps all secondary workspaces reachable on a phone using the keyboard", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await installApiStub(page, { welcomeSeen: true });
  await page.goto("/");

  const tools = workspaceTools(page);
  const panel = page.locator("#workspace-tools");
  const tabs = page.getByRole("tablist", { name: "Workspaces" }).getByRole("tab");
  await expect(tabs).toHaveText(["Images", "Video", "History", "Chat", "Models"]);
  await expect(page.getByRole("button", { name: "Scroll workspaces right" })).toBeHidden();
  await expect(tabs.last()).toBeInViewport({ ratio: 0.99 });
  await expect(panel).toBeHidden();
  await tools.focus();
  await page.keyboard.press("Enter");
  await expect(tools).toHaveAttribute("aria-expanded", "true");
  await expect(panel.getByRole("button")).toHaveText([
    "TTS", "Transcribe", "Voice", "Notes", "Code", "RAG", "System", "Settings",
  ]);
  await expect(panel).toBeInViewport({ ratio: 0.99 });
  await page.keyboard.press("Tab");
  await expect(panel.getByRole("button", { name: "TTS" })).toBeFocused();
  await page.keyboard.press("Escape");
  await expect(tools).toBeFocused();
  await expect(panel).toBeHidden();
  await tools.click();
  await page.getByRole("tab", { name: "History" }).click();
  await expect(panel).toBeHidden();
  await openTool(page, "Notes");
  await expect(tools).toBeFocused();
  await page.reload();
  await expect(tools).toHaveAccessibleName("Tools: Notes");
  await expect(panel).toBeHidden();
  await expect(page.getByRole("region", { name: "Notes", exact: true })).toBeVisible();
  await tools.click();
  await expect(panel.getByRole("button", { name: "Notes" })).toHaveAttribute("aria-current", "page");
  await expectNoSeriousAxeViolations(page, "header");
});
