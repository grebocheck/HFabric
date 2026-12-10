import { useEffect, useState } from "react";
import { api } from "./api/client";
import type { GpuStatus, QueuePlan } from "./types";

export function useQueuePlan(queueKey: string, gpu?: GpuStatus): QueuePlan | null {
  const [snapshot, setSnapshot] = useState<{ key: string; plan: QueuePlan } | null>(null);
  const key = JSON.stringify([
    queueKey, gpu?.resident, gpu?.model_id, gpu?.pin?.id, gpu?.pin?.model_id,
    gpu?.lanes?.map((lane) => lane.id) ?? [],
  ]);

  useEffect(() => {
    let active = true;
    api.queuePlan()
      .then((plan) => {
        if (active) setSnapshot({ key, plan });
      })
      .catch(() => {
        if (active) setSnapshot(null);
      });
    return () => { active = false; };
  }, [key]);

  return snapshot?.key === key ? snapshot.plan : null;
}
