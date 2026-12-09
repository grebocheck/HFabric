import { Suspense, useId, useState, type KeyboardEvent, type ReactNode } from "react";
import { SkeletonRows } from "./WorkspaceChrome";

type WorkspaceModeTabsProps<Mode extends string> = {
  label: string;
  modes: readonly { id: Mode; label: string }[];
  value: Mode;
  onChange: (mode: Mode) => void;
  children: ReactNode;
};

export function WorkspaceModeTabs<Mode extends string>({
  label,
  modes,
  value,
  onChange,
  children,
}: WorkspaceModeTabsProps<Mode>) {
  const id = useId();
  const [focusedMode, setFocusedMode] = useState<Mode | null>(null);
  const tabId = (mode: Mode) => `${id}-${mode}-tab`;
  const panelId = (mode: Mode) => `${id}-${mode}-panel`;

  function moveFocus(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    let next: number;
    switch (event.key) {
      case "ArrowRight": next = (index + 1) % modes.length; break;
      case "ArrowLeft": next = (index - 1 + modes.length) % modes.length; break;
      case "Home": next = 0; break;
      case "End": next = modes.length - 1; break;
      default: return;
    }
    event.preventDefault();
    event.currentTarget.parentElement?.querySelectorAll<HTMLButtonElement>('[role="tab"]')[next]?.focus();
  }

  return (
    <>
      <div
        role="tablist"
        aria-label={label}
        className="mb-3 flex shrink-0 items-center gap-1 self-start rounded-lg border border-line bg-control p-1"
        onBlur={(event) => {
          if (!event.currentTarget.contains(event.relatedTarget)) setFocusedMode(null);
        }}
      >
        {modes.map((mode, index) => (
          <button
            key={mode.id}
            id={tabId(mode.id)}
            type="button"
            role="tab"
            aria-selected={value === mode.id}
            aria-controls={panelId(mode.id)}
            tabIndex={(focusedMode ?? value) === mode.id ? 0 : -1}
            onFocus={() => setFocusedMode(mode.id)}
            onKeyDown={(event) => moveFocus(event, index)}
            onClick={() => onChange(mode.id)}
            className={`rounded-md px-3 py-1 text-sm font-medium transition focus-visible:ring-2 focus-visible:ring-accent ${
              value === mode.id
                ? "bg-accent text-ui-inverse shadow-sm"
                : "text-ui-muted hover:bg-control-hover hover:text-ui"
            }`}
          >
            {mode.label}
          </button>
        ))}
      </div>
      {modes.map((mode) => {
        const selected = value === mode.id;
        return (
          <div
            key={mode.id}
            id={panelId(mode.id)}
            role="tabpanel"
            aria-labelledby={tabId(mode.id)}
            hidden={!selected}
            tabIndex={selected ? 0 : undefined}
            className={selected ? "flex min-h-0 min-w-0 flex-1 flex-col overflow-hidden" : undefined}
          >
            {selected ? (
              <Suspense
                fallback={
                  <div className="rounded-lg border border-line bg-surface p-4" aria-busy="true">
                    <span className="sr-only">Loading {mode.label}</span>
                    <SkeletonRows rows={6} />
                  </div>
                }
              >
                {children}
              </Suspense>
            ) : null}
          </div>
        );
      })}
    </>
  );
}
