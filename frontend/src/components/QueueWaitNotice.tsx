import type { QueuePlan } from "../types";

export function QueueWaitNotice({ plan }: { plan: QueuePlan | null }) {
  const blocked = plan?.blocked ?? 0;
  if (!blocked) return null;
  const reason = plan?.blocked_reason === "voice_lane"
    ? "A voice operation is using the GPU."
    : plan?.blocked_reason === "resident_pinned"
      ? "Only jobs for the pinned model can run."
      : "GPU resources are currently unavailable.";
  return (
    <p role="status" className="mt-2 rounded-md border border-info-border bg-info-bg px-2.5 py-1.5 text-xs leading-4 text-info-fg">
      <strong>{blocked} {blocked === 1 ? "job" : "jobs"} waiting.</strong> {reason}
    </p>
  );
}
