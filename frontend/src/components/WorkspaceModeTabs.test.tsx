import { useState } from "react";
import { cleanup, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it } from "vitest";
import { WorkspaceModeTabs } from "./WorkspaceModeTabs";

const modes = [{ id: "generate", label: "Generate" }, { id: "edit", label: "Edit" }] as const;

function Example() {
  const [mode, setMode] = useState<"generate" | "edit">("generate");
  return (
    <WorkspaceModeTabs label="Image mode" modes={modes} value={mode} onChange={setMode}>
      {mode === "generate" ? "Generate content" : "Edit content"}
    </WorkspaceModeTabs>
  );
}

afterEach(cleanup);

describe("WorkspaceModeTabs", () => {
  it("moves focus without activating a mode until Enter or Space", async () => {
    const user = userEvent.setup();
    render(<Example />);
    const generate = screen.getByRole("tab", { name: "Generate" });
    const edit = screen.getByRole("tab", { name: "Edit" });
    await user.tab();
    expect(document.activeElement).toBe(generate);
    await user.keyboard("{ArrowLeft}");
    expect(document.activeElement).toBe(edit);
    expect(generate.getAttribute("aria-selected")).toBe("true");
    expect(screen.getByRole("tabpanel", { name: "Generate" }).textContent).toBe("Generate content");
    await user.keyboard("{Enter}");
    expect(document.activeElement).toBe(edit);
    expect(edit.getAttribute("aria-selected")).toBe("true");
    expect(screen.getByRole("tabpanel", { name: "Edit" }).textContent).toBe("Edit content");
    await user.keyboard("{Home}");
    expect(document.activeElement).toBe(generate);
    await user.keyboard("{End}");
    expect(document.activeElement).toBe(edit);
    await user.keyboard("{ArrowRight}");
    expect(document.activeElement).toBe(generate);
    await user.keyboard(" ");
    expect(generate.getAttribute("aria-selected")).toBe("true");
  });

  it("links panels to their tabs, preserving click selection", async () => {
    const user = userEvent.setup();
    render(<Example />);
    const edit = screen.getByRole("tab", { name: "Edit" });
    const editPanel = document.getElementById(edit.getAttribute("aria-controls") ?? "");
    expect(editPanel?.hidden).toBe(true);
    await user.click(edit);
    expect(screen.getByRole("tabpanel", { name: "Edit" })).toBe(editPanel);
    expect(editPanel?.getAttribute("aria-labelledby")).toBe(edit.id);
    expect(screen.queryByRole("tabpanel", { name: "Generate" })).toBeNull();
  });
});
