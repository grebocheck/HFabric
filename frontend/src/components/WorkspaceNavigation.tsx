import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { getToolWorkspace, PRIMARY_WORKSPACES as tabs, type View } from "../workspaces";
import { WorkspaceTools } from "./WorkspaceTools";

type WorkspaceNavigationProps = {
  view: View;
  onView: (view: View) => void;
  onPrefetch?: (view: View) => void;
};

export function WorkspaceNavigation({ view, onView, onPrefetch }: WorkspaceNavigationProps) {
  const activeTool = getToolWorkspace(view);
  const shellRef = useRef<HTMLDivElement>(null);
  const viewportRef = useRef<HTMLDivElement>(null);
  const stripRef = useRef<HTMLDivElement>(null);
  const tabRefs = useRef(new Map<View, HTMLButtonElement>());
  const [edges, setEdges] = useState({ overflow: false, previous: false, next: false });

  function revealTab(viewport: HTMLDivElement, tab: HTMLButtonElement | undefined) {
    if (!tab) return;
    const { left, right } = tab.getBoundingClientRect();
    const box = viewport.getBoundingClientRect();
    const inset = 4;
    if (left < box.left + inset) {
      viewport.scrollLeft += left - box.left - inset;
    } else if (right > box.right - inset) {
      viewport.scrollLeft += right - box.right + inset;
    }
  }

  useLayoutEffect(() => {
    const viewport = viewportRef.current;
    if (viewport) revealTab(viewport, tabRefs.current.get(view));
  }, [view, edges.overflow]);

  useEffect(() => {
    const shell = shellRef.current;
    const viewport = viewportRef.current;
    const strip = stripRef.current;
    if (!shell || !viewport || !strip) return;

    const updateEdges = () => {
      // Compare content against the whole row, not the narrower viewport with arrows.
      const overflow = strip.scrollWidth > shell.clientWidth + 1;
      const previous = viewport.scrollLeft > 1;
      const next = viewport.scrollWidth - viewport.clientWidth - viewport.scrollLeft > 1;
      setEdges((current) =>
        current.overflow === overflow && current.previous === previous && current.next === next
          ? current
          : { overflow, previous, next },
      );
    };

    const resize = new ResizeObserver(() => {
      const selected = strip.querySelector<HTMLButtonElement>('[aria-selected="true"]');
      revealTab(viewport, selected ?? undefined);
      updateEdges();
    });
    resize.observe(shell);
    resize.observe(viewport);
    resize.observe(strip);
    viewport.addEventListener("scroll", updateEdges, { passive: true });
    return () => {
      resize.disconnect();
      viewport.removeEventListener("scroll", updateEdges);
    };
  }, []);

  const scroll = (direction: -1 | 1) => {
    const viewport = viewportRef.current;
    if (!viewport) return;
    viewport.scrollBy({
      left: direction * Math.max(64, viewport.clientWidth * 0.75),
      behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth",
    });
  };

  const keyboardTarget = (index: number, key: string) => {
    if (key === "ArrowRight") return tabs[(index + 1) % tabs.length];
    if (key === "ArrowLeft") return tabs[(index - 1 + tabs.length) % tabs.length];
    if (key === "Home") return tabs[0];
    if (key === "End") return tabs[tabs.length - 1];
    return undefined;
  };

  const scrollButtonClass = "ui-button grid size-9 shrink-0 place-items-center rounded-md text-ui-muted focus-visible:ring-2 focus-visible:ring-accent";

  return (
    <nav aria-label="Workspace navigation" className="col-span-2 row-start-2 flex min-w-0 items-center gap-1 md:col-span-1 md:col-start-2 md:row-start-1">
      <div ref={shellRef} className="flex min-w-0 flex-1 items-center rounded-lg border border-line bg-control">
        {edges.overflow ? (
          <button type="button" aria-label="Scroll workspaces left" title="Scroll workspaces left"
            aria-controls="workspace-navigation-scroll" disabled={!edges.previous} onClick={() => scroll(-1)}
            className={scrollButtonClass}>
            <svg aria-hidden="true" width="14" height="14" viewBox="0 0 16 16" fill="none">
              <path d="m10 3-5 5 5 5" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </button>
        ) : null}
        <div ref={viewportRef} id="workspace-navigation-scroll"
          role="tablist" aria-label="Workspaces" aria-orientation="horizontal"
          className="min-w-0 flex-1 overflow-x-auto [scrollbar-width:none] [&::-webkit-scrollbar]:hidden">
          <div ref={stripRef} role="presentation" className="flex w-max min-w-full items-center gap-0.5 p-1 sm:gap-1">
            {tabs.map((tab, index) => (
              <button
                ref={(node) => {
                  if (node) tabRefs.current.set(tab.id, node);
                  else tabRefs.current.delete(tab.id);
                }}
                id={`workspace-tab-${tab.id}`}
                key={tab.id}
                type="button"
                role="tab"
                aria-selected={view === tab.id}
                aria-controls={`workspace-panel-${tab.id}`}
                tabIndex={view === tab.id || (activeTool && index === 0) ? 0 : -1}
                onClick={() => onView(tab.id)}
                onMouseEnter={() => onPrefetch?.(tab.id)}
                onFocus={() => onPrefetch?.(tab.id)}
                onKeyDown={(event) => {
                  if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
                  const target = keyboardTarget(index, event.key);
                  if (!target) return;
                  event.preventDefault();
                  onView(target.id);
                  tabRefs.current.get(target.id)?.focus({ preventScroll: true });
                }}
                className={`shrink-0 whitespace-nowrap rounded-md px-1.5 py-1.5 sm:px-3 text-sm font-medium transition focus-visible:ring-2 focus-visible:ring-accent ${
                  view === tab.id
                    ? "bg-accent text-ui-inverse shadow-sm"
                    : "text-ui-muted hover:bg-control-hover hover:text-ui"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>
        {edges.overflow ? (
          <button type="button" aria-label="Scroll workspaces right" title="Scroll workspaces right"
            aria-controls="workspace-navigation-scroll" disabled={!edges.next} onClick={() => scroll(1)}
            className={scrollButtonClass}>
            <svg aria-hidden="true" width="14" height="14" viewBox="0 0 16 16" fill="none">
              <path d="m6 3 5 5-5 5" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
          </button>
        ) : null}
      </div>
      <WorkspaceTools view={view} onView={onView} onPrefetch={onPrefetch} />
    </nav>
  );
}
