import type { ConversionResult, Health, Job, ReviewPatch } from "./types";

export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000";

class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData
        ? {}
        : { "Content-Type": "application/json" }),
      ...init?.headers,
    },
  });
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = await response.json();
      detail = body.detail ?? detail;
    } catch {
      /* non-JSON error body; keep the status text */
    }
    throw new ApiError(detail, response.status);
  }
  return (await response.json()) as T;
}

export const api = {
  health: () => request<Health>("/api/health"),

  upload: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<{ id: string; status: string }>("/api/jobs", {
      method: "POST",
      body: form,
    });
  },

  job: (id: string) => request<Job>(`/api/jobs/${id}`),

  jobs: () => request<{ jobs: Job[] }>("/api/jobs"),

  review: (id: string, patch: ReviewPatch) =>
    request<{ id: string; status: string; edits: number }>(
      `/api/jobs/${id}/review`,
      { method: "POST", body: JSON.stringify(patch) },
    ),

  remove: (id: string) =>
    request<{ deleted: string }>(`/api/jobs/${id}`, { method: "DELETE" }),

  sourceUrl: (id: string) => `${API_BASE}/api/jobs/${id}/source`,
  debugUrl: (id: string, name: string) =>
    `${API_BASE}/api/jobs/${id}/debug/${name}`,
  ifcUrl: (id: string) => `${API_BASE}/api/jobs/${id}/ifc`,
};

/**
 * Poll a job until it leaves the queued/running states.
 *
 * Backs off from 400 ms to 2 s. A conversion is 2-8 seconds, so a fixed fast
 * poll would fire twenty pointless requests; a fixed slow one would make a
 * two-second job feel like five.
 */
export async function pollJob(
  id: string,
  onUpdate: (job: Job) => void,
  signal?: AbortSignal,
): Promise<Job> {
  let delay = 400;
  for (;;) {
    if (signal?.aborted) throw new Error("aborted");
    const job = await api.job(id);
    onUpdate(job);
    if (job.status === "done" || job.status === "error") return job;
    await new Promise((resolve) => setTimeout(resolve, delay));
    delay = Math.min(delay * 1.4, 2000);
  }
}

export function resultOf(job: Job | null): ConversionResult | null {
  return job?.result ?? null;
}
