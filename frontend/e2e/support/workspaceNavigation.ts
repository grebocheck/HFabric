import type { Page } from "@playwright/test";

export function workspaceTools(page: Page) {
  return page.getByRole("navigation", { name: "Workspace navigation" })
    .getByRole("button", { name: /^Tools(?:: |$)/ });
}

export async function openTool(page: Page, name: string) {
  await workspaceTools(page).click();
  await page.locator("#workspace-tools").getByRole("button", { name, exact: true }).click();
}
