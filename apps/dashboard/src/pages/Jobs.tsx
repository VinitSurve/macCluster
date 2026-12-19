import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Play, RotateCcw, Sparkles, Square, X } from 'lucide-react';
import { Badge, Button, Card, statusVariant } from '../components/ui';
import { apiFetch, shortTime } from '../lib/api';
import type { AITroubleshootResponse, JobDetail, JobPriority, JobSummary } from '../types';

const DEFAULT_PARAMS: Record<string, string> = {
  cpu_benchmark: JSON.stringify({ iterations: 250000, workers: 2, mode: 'mixed' }, null, 2),
  matrix_multiply: JSON.stringify({ size: 128, repeats: 2, seed: 42 }, null, 2),
  data_processing: JSON.stringify(
    {
      csv_text: 'node,latency_ms\nmac,12.5\nwin10,24.2\nmac,11.8\nwin11,19.6\n',
      numeric_column: 'latency_ms',
      group_by_column: 'node',
      chunk_size: 100,
    },
    null,
    2
  ),
  file_processing: JSON.stringify(
    { inline_text: 'MacCluster integrity test payload\nline 2\n', verify_utf8: true },
    null,
    2
  ),
  ai_inference: JSON.stringify(
    {
      operation: 'generate',
      model: 'qwen3:8b',
      prompt: 'State one benefit of heterogeneous distributed scheduling in one sentence.',
      max_tokens: 128,
      think: false,
    },
    null,
    2
  ),
};

export function JobsPage() {
  const qc = useQueryClient();
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [taskType, setTaskType] = useState('cpu_benchmark');
  const [title, setTitle] = useState('');
  const [priority, setPriority] = useState<JobPriority>('normal');
  const [ramMb, setRamMb] = useState(256);
  const [paramsText, setParamsText] = useState(DEFAULT_PARAMS.cpu_benchmark);
  const [submitErr, setSubmitErr] = useState<string | null>(null);
  const [troubleshoot, setTroubleshoot] = useState<AITroubleshootResponse | null>(null);

  const { data: jobs = [] } = useQuery({
    queryKey: ['jobs'],
    queryFn: () => apiFetch<JobSummary[]>('/jobs?limit=100'),
    refetchInterval: 2500,
  });

  const { data: selected } = useQuery({
    queryKey: ['job', selectedId],
    queryFn: () => apiFetch<JobDetail>(`/jobs/${selectedId}`),
    enabled: Boolean(selectedId),
    refetchInterval: 2500,
  });

  const submitJob = useMutation({
    mutationFn: () => {
      setSubmitErr(null);
      const parsed = JSON.parse(paramsText);
      return apiFetch<JobDetail>('/jobs', {
        method: 'POST',
        body: JSON.stringify({
          task_type: taskType,
          title: title.trim() || undefined,
          priority,
          parameters: parsed,
          resources: {
            estimated_ram_mb: ramMb,
            min_cpu_cores: 1,
          },
        }),
      });
    },
    onSuccess: (created) => {
      setSelectedId(created.job_id);
      qc.invalidateQueries({ queryKey: ['jobs'] });
    },
    onError: (e: Error) => setSubmitErr(e.message),
  });

  const cancelJob = useMutation({
    mutationFn: (id: string) => apiFetch(`/jobs/${id}/cancel`, { method: 'POST' }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['jobs'] });
      if (selectedId) qc.invalidateQueries({ queryKey: ['job', selectedId] });
    },
  });

  const retryJob = useMutation({
    mutationFn: (id: string) => apiFetch(`/jobs/${id}/retry`, { method: 'POST' }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ['jobs'] });
      if (selectedId) qc.invalidateQueries({ queryKey: ['job', selectedId] });
    },
  });

  const explainJob = useMutation({
    mutationFn: (id: string) =>
      apiFetch<AITroubleshootResponse>('/ai/troubleshoot', {
        method: 'POST',
        body: JSON.stringify({ job_id: id }),
      }),
    onSuccess: (res) => setTroubleshoot(res),
  });

  return (
    <div className="space-y-6">
      <Card className="p-5">
        <h2 className="text-sm font-semibold text-white">Submit Workload Job</h2>
        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-4">
          <div>
            <label className="mb-1 block text-[11px] text-slate-400">Workload Type</label>
            <select
              value={taskType}
              onChange={(e) => {
                const next = e.target.value;
                setTaskType(next);
                setParamsText(DEFAULT_PARAMS[next] ?? '{}');
                setRamMb(next === 'ai_inference' ? 6144 : next === 'matrix_multiply' ? 512 : 256);
              }}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-100 outline-none focus:border-cyan-500"
            >
              {Object.keys(DEFAULT_PARAMS).map((k) => (
                <option key={k} value={k}>
                  {k}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-slate-400">Title (optional)</label>
            <input
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="e.g. Acceptance matrix run"
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-100 outline-none focus:border-cyan-500"
            />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-slate-400">Priority</label>
            <select
              value={priority}
              onChange={(e) => setPriority(e.target.value as JobPriority)}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-100 outline-none focus:border-cyan-500"
            >
              <option value="low">low</option>
              <option value="normal">normal</option>
              <option value="high">high</option>
              <option value="critical">critical</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-slate-400">Estimated RAM (MB)</label>
            <input
              type="number"
              min={64}
              max={65536}
              value={ramMb}
              onChange={(e) => setRamMb(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-xs text-slate-100 outline-none focus:border-cyan-500"
            />
          </div>
        </div>
        <div className="mt-3">
          <label className="mb-1 block text-[11px] text-slate-400">Parameters (JSON)</label>
          <textarea
            rows={4}
            value={paramsText}
            onChange={(e) => setParamsText(e.target.value)}
            className="w-full rounded-lg border border-slate-700 bg-slate-950 p-3 font-mono text-[11px] text-cyan-100 outline-none focus:border-cyan-500"
          />
        </div>
        {submitErr && <p className="mt-2 text-xs text-rose-400">{submitErr}</p>}
        <div className="mt-3 flex justify-end">
          <Button variant="primary" onClick={() => submitJob.mutate()} disabled={submitJob.isPending}>
            <Play className="h-3.5 w-3.5" />
            Queue Job
          </Button>
        </div>
      </Card>

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        <Card className="overflow-hidden xl:col-span-2">
          <div className="border-b border-slate-800/80 px-5 py-3.5 text-sm font-semibold text-white">
            Jobs ({jobs.length})
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800/80 bg-[#0b1017] text-[11px] uppercase text-slate-500">
                <tr>
                  <th className="px-4 py-2.5">Job</th>
                  <th className="px-3 py-2.5">Status</th>
                  <th className="px-3 py-2.5">Node</th>
                  <th className="px-3 py-2.5">Progress</th>
                  <th className="px-4 py-2.5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {jobs.map((j) => (
                  <tr
                    key={j.job_id}
                    onClick={() => {
                      setSelectedId(j.job_id);
                      setTroubleshoot(null);
                    }}
                    className={`cursor-pointer hover:bg-slate-800/35 ${
                      selectedId === j.job_id ? 'bg-cyan-500/8' : ''
                    }`}
                  >
                    <td className="px-4 py-3">
                      <div className="font-medium text-slate-100">{j.title}</div>
                      <div className="font-mono text-[10px] text-slate-500">
                        {j.task_type} · {j.job_id}
                      </div>
                    </td>
                    <td className="px-3 py-3">
                      <Badge variant={statusVariant(j.status)}>{j.status}</Badge>
                    </td>
                    <td className="px-3 py-3 text-slate-300">{j.assigned_node_name ?? 'queued'}</td>
                    <td className="px-3 py-3">
                      <div className="flex items-center gap-2">
                        <div className="h-1.5 w-20 overflow-hidden rounded-full bg-slate-800">
                          <div
                            className="h-full bg-cyan-400 transition-all"
                            style={{ width: `${Math.round(j.progress * 100)}%` }}
                          />
                        </div>
                        <span className="font-mono text-[10px] tabular-nums text-slate-400">
                          {Math.round(j.progress * 100)}%
                        </span>
                      </div>
                    </td>
                    <td className="px-4 py-3 text-right" onClick={(e) => e.stopPropagation()}>
                      <div className="inline-flex gap-1">
                        {['queued', 'assigned', 'running'].includes(j.status) && (
                          <Button size="sm" variant="danger" onClick={() => cancelJob.mutate(j.job_id)}>
                            <Square className="h-3 w-3" />
                          </Button>
                        )}
                        {['failed', 'cancelled', 'timed_out'].includes(j.status) && (
                          <Button size="sm" variant="secondary" onClick={() => retryJob.mutate(j.job_id)}>
                            <RotateCcw className="h-3 w-3" />
                          </Button>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <Card className="p-5">
          {!selected ? (
            <p className="py-12 text-center text-xs text-slate-500">
              Select a job to inspect logs, scheduler explanation, and result JSON.
            </p>
          ) : (
            <div className="space-y-4">
              <div className="flex items-start justify-between">
                <div>
                  <h3 className="text-sm font-semibold text-white">{selected.title}</h3>
                  <p className="font-mono text-[10px] text-slate-500">{selected.job_id}</p>
                </div>
                <button onClick={() => setSelectedId(null)} className="cursor-pointer text-slate-500 hover:text-white">
                  <X className="h-4 w-4" />
                </button>
              </div>
              <div className="flex flex-wrap gap-2">
                <Badge variant={statusVariant(selected.status)}>{selected.status}</Badge>
                <Badge>{selected.priority}</Badge>
                <Badge variant="muted">{selected.estimated_ram_mb} MB</Badge>
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() => explainJob.mutate(selected.job_id)}
                  disabled={explainJob.isPending}
                >
                  <Sparkles className="h-3 w-3" />
                  AI Explain
                </Button>
              </div>
              {selected.error_message && (
                <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 p-2.5 text-xs text-rose-200">
                  {selected.error_message}
                </div>
              )}
              {troubleshoot && (
                <div className="rounded-lg border border-cyan-500/30 bg-cyan-500/10 p-3 text-xs text-cyan-100">
                  <div className="mb-1 text-[10px] uppercase text-cyan-300">
                    {troubleshoot.model} {troubleshoot.offline_fallback ? '(offline fallback)' : ''}
                  </div>
                  <p className="whitespace-pre-wrap">{troubleshoot.explanation}</p>
                </div>
              )}
              {selected.scheduler_explanation && (
                <div>
                  <div className="mb-1 text-[10px] uppercase tracking-wider text-slate-500">
                    Scheduler Decision
                  </div>
                  <p className="rounded-lg border border-slate-800 bg-[#0b1017] p-2.5 text-xs text-slate-300">
                    {selected.scheduler_explanation.summary}
                  </p>
                </div>
              )}
              {selected.result && (
                <div>
                  <div className="mb-1 text-[10px] uppercase tracking-wider text-slate-500">Result</div>
                  <pre className="max-h-56 overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-[10px] text-emerald-300">
                    {JSON.stringify(selected.result, null, 2)}
                  </pre>
                </div>
              )}
              <div>
                <div className="mb-1 text-[10px] uppercase tracking-wider text-slate-500">Logs</div>
                <div className="max-h-40 space-y-1 overflow-auto rounded-lg border border-slate-800 bg-slate-950 p-2.5 font-mono text-[10px]">
                  {selected.logs.map((l, idx) => (
                    <div key={idx} className="text-slate-400">
                      <span className="text-slate-600">{shortTime(l.ts)}</span>{' '}
                      <span className={l.level === 'ERROR' ? 'text-rose-400' : l.level === 'WARN' ? 'text-amber-400' : 'text-cyan-400'}>
                        [{l.level}]
                      </span>{' '}
                      {l.message}
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
