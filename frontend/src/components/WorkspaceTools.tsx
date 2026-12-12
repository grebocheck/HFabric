import { useEffect, useRef, useState } from "react";
import { getToolWorkspace, TOOL_GROUPS, WORKSPACES, type View } from "../workspaces";

type WorkspaceToolsProps = {
  view: View;
  onView: (view: View) => void;
  onPrefetch?: (view: View) => void;
};

export function WorkspaceTools({ view, onView, onPrefetch }: WorkspaceToolsProps) {
  const [open, setOpen] = useState(false);
  const root = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);
  const active = getToolWorkspace(view);

  useEffect(() => {
    const container = root.current;
    if (!open || !container) return;
    const closeOutside = (event: Event) => {
      if (event.target instanceof Node && !container.contains(event.target)) setOpen(false);
    };
    const escape = (event: KeyboardEvent) => {
      if (event.key !== "Escape") return;
      event.preventDefault();
      event.stopPropagation();
      closeAndFocus();
    };
    document.addEventListener("pointerdown", closeOutside);
    document.addEventListener("focusin", closeOutside);
    container.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", closeOutside);
      document.removeEventListener("focusin", closeOutside);
      container.removeEventListener("keydown", escape);
    };
  }, [open]);

  function closeAndFocus() {
    setOpen(false);
    trigger.current?.focus();
  }

  return (
    <div ref={root} className="relative shrink-0">
      <button
        ref={trigger}
        type="button"
        aria-label={active ? `Tools: ${active.label}` : undefined}
        aria-expanded={open}
        aria-controls="workspace-tools"
        onClick={() => setOpen((previous) => !previous)}
        className={`ui-button inline-flex h-9 items-center gap-1 whitespace-nowrap rounded-md border border-line px-2 text-sm sm:gap-1.5 sm:px-2.5 font-medium focus-visible:ring-2 focus-visible:ring-accent ${active
          ? "bg-accent text-ui-inverse"
          : "bg-control text-ui-muted hover:bg-control-hover hover:text-ui"
        }`}
      >
        Tools
        {active ? <span className="hidden lg:inline">· {active.label}</span> : null}
        <svg aria-hidden="true" width="12" height="12" viewBox="0 0 16 16" fill="none"
          className={open ? "rotate-180" : undefined}>
          <path d="m4 6 4 4 4-4" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
        </svg>
      </button>
      <div
        id="workspace-tools"
        hidden={!open}
        className="absolute right-0 top-full z-40 mt-2 max-h-[65dvh] w-52 max-w-[calc(100vw-1.5rem)] overflow-y-auto rounded-xl border border-line bg-base p-1.5 shadow-xl"
      >
        {TOOL_GROUPS.map((group) => (
          <div key={group} role="group" aria-label={group} className="border-b border-line pb-1 last:border-0 last:pb-0">
            <div aria-hidden="true" className="px-2.5 pb-0.5 pt-2 text-xs font-semibold text-ui-subtle">{group}</div>
            {WORKSPACES.filter((workspace) => workspace.group === group).map(({ id, label }) => (
              <button
                key={id}
                type="button"
                aria-current={view === id ? "page" : undefined}
                onClick={() => {
                  onView(id);
                  closeAndFocus();
                }}
                onMouseEnter={() => onPrefetch?.(id)}
                onFocus={() => onPrefetch?.(id)}
                className={`flex min-h-8 w-full items-center rounded-md px-2.5 py-1 text-left text-sm focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-accent ${view === id
                  ? "bg-control-active font-semibold text-ui"
                  : "text-ui-muted hover:bg-control-hover hover:text-ui"
                }`}
              >
                {label}
              </button>
            ))}
          </div>
        ))}
      </div>
    </div>
  );
}
