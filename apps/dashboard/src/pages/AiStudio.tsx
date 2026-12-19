import { useState } from 'react';
import { useMutation, useQuery } from '@tanstack/react-query';
import { Bot, Send, Sparkles, Wand2 } from 'lucide-react';
import { Badge, Button, Card } from '../components/ui';
import { apiFetch } from '../lib/api';
import type { AIPlanResponse, AIStatus, AITroubleshootResponse, InferenceResponse } from '../types';

export function AiStudioPage() {
  const { data: status } = useQuery({
    queryKey: ['ai-status'],
    queryFn: () => apiFetch<AIStatus>('/ai/status'),
    refetchInterval: 10000,
  });

  const [prompt, setPrompt] = useState(
    'Explain in two sentences why independent physical RAM pools cannot be treated as one 48 GB unified address space.'
  );
  const [model, setModel] = useState('');
  const [think, setThink] = useState(false);
  const [dispatchToCluster, setDispatchToCluster] = useState(false);
  const [planInput, setPlanInput] = useState('Run a medium matrix multiplication benchmark across the cluster');
  const [inferOut, setInferOut] = useState<InferenceResponse | null>(null);
  const [planOut, setPlanOut] = useState<AIPlanResponse | null>(null);
  const [summaryOut, setSummaryOut] = useState<AITroubleshootResponse | null>(null);

  const chosenModel = model || status?.default_model || 'qwen3:8b';

  const runInfer = useMutation({
    mutationFn: () =>
      apiFetch<InferenceResponse>('/inference', {
        method: 'POST',
        body: JSON.stringify({
          prompt,
          model: chosenModel,
          think,
          max_tokens: 384,
          dispatch_to_cluster: dispatchToCluster,
        }),
      }),
    onSuccess: (d) => setInferOut(d),
  });

  const runPlan = useMutation({
    mutationFn: () =>
      apiFetch<AIPlanResponse>('/ai/plan', {
        method: 'POST',
        body: JSON.stringify({ description: planInput, model: chosenModel }),
      }),
    onSuccess: (d) => setPlanOut(d),
  });

  const submitPlanned = useMutation({
    mutationFn: () => {
      if (!planOut) throw new Error('No plan');
      return apiFetch('/jobs', {
        method: 'POST',
        body: JSON.stringify(planOut.proposed_job),
      });
    },
  });

  const runSummary = useMutation({
    mutationFn: () => apiFetch<AITroubleshootResponse>('/ai/summary', { method: 'POST' }),
    onSuccess: (d) => setSummaryOut(d),
  });

  return (
    <div className="space-y-6">
      <Card className="flex flex-wrap items-center justify-between gap-3 p-4">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-violet-500/30 bg-violet-500/12 text-violet-300">
            <Bot className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h2 className="text-sm font-semibold text-white">Local AI Studio</h2>
              <Badge variant={status?.available ? 'success' : 'warning'}>
                {status?.available ? `Ollama ${status.version ?? ''} Online` : 'Offline Mode'}
              </Badge>
            </div>
            <p className="text-xs text-slate-400">
              100% local inference via {status?.base_url ?? 'Ollama'} — zero cloud API keys or external data exfiltration.
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <select
            value={chosenModel}
            onChange={(e) => setModel(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 font-mono text-xs text-cyan-200"
          >
            {(status?.models?.length ? status.models : ['qwen3:8b']).map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
          <Button variant="secondary" size="sm" onClick={() => runSummary.mutate()} disabled={runSummary.isPending}>
            <Sparkles className="h-3.5 w-3.5" />
            Cluster Summary
          </Button>
        </div>
      </Card>

      {summaryOut && (
        <Card className="border-violet-500/30 p-4 text-xs text-slate-200">
          <div className="mb-1 flex items-center justify-between text-[11px] text-violet-300">
            <span>Executive Summary ({summaryOut.model})</span>
            <span className="font-mono tabular-nums">{summaryOut.latency_ms.toFixed(0)} ms</span>
          </div>
          <p className="whitespace-pre-wrap leading-relaxed">{summaryOut.explanation}</p>
        </Card>
      )}

      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        {/* Direct Inference */}
        <Card className="flex flex-col p-5">
          <h3 className="text-sm font-semibold text-white">Direct / Cluster Inference</h3>
          <textarea
            rows={4}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            className="mt-3 w-full rounded-lg border border-slate-700 bg-slate-950 p-3 text-xs text-slate-100 outline-none focus:border-cyan-500"
          />
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
            <div className="flex items-center gap-4">
              <label className="flex cursor-pointer items-center gap-1.5">
                <input type="checkbox" checked={think} onChange={(e) => setThink(e.target.checked)} />
                Thinking mode
              </label>
              <label className="flex cursor-pointer items-center gap-1.5">
                <input
                  type="checkbox"
                  checked={dispatchToCluster}
                  onChange={(e) => setDispatchToCluster(e.target.checked)}
                />
                Queue as cluster job
              </label>
            </div>
            <Button variant="primary" onClick={() => runInfer.mutate()} disabled={runInfer.isPending}>
              <Send className="h-3.5 w-3.5" />
              {runInfer.isPending ? 'Generating…' : 'Run Inference'}
            </Button>
          </div>
          {inferOut && (
            <div className="mt-4 rounded-lg border border-slate-800 bg-slate-950 p-3 text-xs">
              <div className="mb-2 flex flex-wrap gap-2 text-[10px] font-mono text-slate-400">
                <Badge variant="info">{inferOut.model}</Badge>
                <Badge>{inferOut.provider}</Badge>
                <span>{inferOut.duration_ms.toFixed(0)} ms</span>
                {inferOut.tokens_per_sec && <span className="text-emerald-300">{inferOut.tokens_per_sec} tok/s</span>}
                {inferOut.eval_count && <span>{inferOut.eval_count} tok</span>}
              </div>
              {inferOut.error ? (
                <p className="text-rose-300">{inferOut.error}</p>
              ) : (
                <p className="whitespace-pre-wrap leading-relaxed text-slate-100">{inferOut.response_text}</p>
              )}
            </div>
          )}
        </Card>

        {/* NL Task Planner */}
        <Card className="flex flex-col p-5">
          <div className="flex items-center gap-2">
            <Wand2 className="h-4 w-4 text-cyan-400" />
            <h3 className="text-sm font-semibold text-white">AI-Assisted Workload Planner</h3>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Qwen3:8B proposes a structured workload plan, then the deterministic scheduler validates it before execution.
          </p>
          <textarea
            rows={3}
            value={planInput}
            onChange={(e) => setPlanInput(e.target.value)}
            className="mt-3 w-full rounded-lg border border-slate-700 bg-slate-950 p-3 text-xs text-slate-100 outline-none focus:border-cyan-500"
          />
          <div className="mt-3 flex justify-end gap-2">
            <Button variant="primary" onClick={() => runPlan.mutate()} disabled={runPlan.isPending}>
              {runPlan.isPending ? 'Planning…' : 'Generate & Validate Plan'}
            </Button>
          </div>
          {planOut && (
            <div className="mt-4 space-y-2.5 rounded-lg border border-slate-800 bg-slate-950 p-3 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <Badge variant={planOut.offline_fallback ? 'warning' : 'success'}>
                  {planOut.offline_fallback ? 'Heuristic fallback' : `Planned by ${planOut.model}`}
                </Badge>
                <span className="font-mono text-[10px] text-slate-500">{planOut.latency_ms.toFixed(0)} ms</span>
              </div>
              <p className="text-slate-300">{planOut.reasoning}</p>
              <pre className="max-h-36 overflow-auto rounded border border-slate-800 bg-[#0a0d12] p-2 font-mono text-[10px] text-cyan-200">
                {JSON.stringify(planOut.proposed_job, null, 2)}
              </pre>
              <div className="rounded border border-slate-800 bg-[#0f141c] p-2 text-[11px] text-slate-300">
                <strong className="text-white">Scheduler Gate:</strong> {planOut.scheduler_validation.summary}
              </div>
              <div className="flex justify-end">
                <Button size="sm" variant="primary" onClick={() => submitPlanned.mutate()} disabled={submitPlanned.isPending}>
                  {submitPlanned.isSuccess ? 'Queued!' : 'Submit Validated Job'}
                </Button>
              </div>
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
