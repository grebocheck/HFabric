import { expect, test } from "@playwright/test";
import { installApiStub } from "./support/apiStub";

test("image modes retain keyboard focus and label their active panel", async ({ page }) => {
  await installApiStub(page, { welcomeSeen: true });
  await page.goto("/");

  const modes = page.getByRole("tablist", { name: "Image mode" });
  const generate = modes.getByRole("tab", { name: "Generate", exact: true });
  const edit = modes.getByRole("tab", { name: "Edit", exact: true });
  await generate.focus();
  await page.keyboard.press("ArrowRight");
  await expect(edit).toBeFocused();
  await expect(generate).toHaveAttribute("aria-selected", "true");

  await page.keyboard.press("Enter");
  await expect(edit).toHaveAttribute("aria-selected", "true");
  await expect(
    page.getByRole("tabpanel", { name: "Edit", exact: true }).getByPlaceholder("Describe what should change..."),
  ).toBeVisible();
  await expect(edit).toBeFocused();
});
