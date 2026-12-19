import { useState } from 'react';
import { useMutation } from '@tanstack/react-query';
import { CheckCircle2, Compass, XCircle } from 'lucide-react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Badge, Button, Card } from '../components/ui';
import { apiFetch } from '../lib/api';
import type { SchedulerExplanation } from '../types';

export function SchedulerPage() {
  const [taskType, setTaskType] = useState('cpu_benchmark');
  const [ramMb, setRamMb] = useState(1024);
  const [minCores, setMinCores] = useState(1);
  const [reqOs, setReqOs] = useState('');
  const [reqRuntime, setReqRuntime] = useState('');
  const [reqModel, setReqModel] = useState('');
  const [requiresCuda, setRequiresCuda] = useState(false);
  const [requiresMetal, setRequiresMetal] = useState(false);
  const [result, setResult] = useState<SchedulerExplanation | null>(null);

  const runDry = useMutation({
    mutationFn: () =>
      apiFetch<SchedulerExplanation>('/scheduler/dry-run', {
        method: 'POST',
        body: JSON.stringify({
          task_type: taskType,
          resources: {
            estimated_ram_mb: ramMb,
            min_cpu_cores: minCores,
            required_os: reqOs || null,
            required_runtime: reqRuntime || null,
            required_model: reqModel || null,
            requires_cuda: requiresCuda,
            requires_metal: requiresMetal,
          },
        }),
      }),
    onSuccess: (data) => setResult(data),
  });

  const chartData =
    result?.candidates
      .filter((c) => c.eligible)
      .map((c) => ({
        name: c.display_name,
        ...c.factor_scores,
      })) ?? [];

  return (
    <div className="space-y-6">
      <Card className="p-5">
        <div className="flex items-center gap-2">
          <Compass className="h-4 w-4 text-cyan-400" />
          <h2 className="text-sm font-semibold text-white">Deterministic Scheduler Dry-Run</h2>
        </div>
        <p className="mt-1 text-xs text-slate-400">
          Inspect hard eligibility gates, per-node RAM safety margins, reservations, and weighted scoring without queueing a job.
        </p>

        <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <div>
            <label className="mb-1 block text-[11px] text-slate-400">Task Type</label>
            <select
              value={taskType}
              onChange={(e) => {
                const v = e.target.value;
                setTaskType(v);
                if (v === 'ai_inference') {
                  setRamMb(6144);
                  setReqRuntime('ollama');
                  setReqModel('qwen3:8b');
                }
              }}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-100"
            >
              <option value="cpu_benchmark">cpu_benchmark</option>
              <option value="matrix_multiply">matrix_multiply</option>
              <option value="data_processing">data_processing</option>
              <option value="file_processing">file_processing</option>
              <option value="ai_inference">ai_inference</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-slate-400">Required RAM (MB)</label>
            <input
              type="number"
              value={ramMb}
              onChange={(e) => setRamMb(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-xs text-slate-100"
            />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-slate-400">Min CPU Cores</label>
            <input
              type="number"
              value={minCores}
              min={1}
              onChange={(e) => setMinCores(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-xs text-slate-100"
            />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-slate-400">Required OS</label>
            <select
              value={reqOs}
              onChange={(e) => setReqOs(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-100"
            >
              <option value="">Any</option>
              <option value="macos">macos</option>
              <option value="windows">windows</option>
              <option value="linux">linux</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-slate-400">Required Runtime</label>
            <input
              value={reqRuntime}
              onChange={(e) => setReqRuntime(e.target.value)}
              placeholder="e.g. ollama"
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-100"
            />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-slate-400">Required Model</label>
            <input
              value={reqModel}
              onChange={(e) => setReqModel(e.target.value)}
              placeholder="e.g. qwen3:8b"
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-100"
            />
          </div>
          <label className="flex cursor-pointer items-center gap-2 pt-5 text-xs text-slate-300">
            <input type="checkbox" checked={requiresCuda} onChange={(e) => setRequiresCuda(e.target.checked)} />
            Requires CUDA
          </label>
          <label className="flex cursor-pointer items-center gap-2 pt-5 text-xs text-slate-300">
            <input type="checkbox" checked={requiresMetal} onChange={(e) => setRequiresMetal(e.target.checked)} />
            Requires Apple Metal
          </label>
        </div>
        <div className="mt-4 flex justify-end">
          <Button variant="primary" onClick={() => runDry.mutate()} disabled={runDry.isPending}>
            Simulate Placement
          </Button>
        </div>
      </Card>

      {result && (
        <div className="space-y-4">
          <Card className="border-cyan-500/30 p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-white">Decision Summary</h3>
              <Badge variant={result.selected_node_id ? 'success' : 'danger'}>
                {result.selected_node_name ? `Winner: ${result.selected_node_name}` : 'No eligible node'}
              </Badge>
            </div>
            <p className="mt-2 text-xs text-slate-300">{result.summary}</p>
            <p className="mt-1 text-[11px] text-slate-500">
              Safety policy: max({result.safety_margin_mb} MB, {(result.safety_ratio * 100).toFixed(0)}% of node total RAM) reserved per node.
            </p>
          </Card>

          {chartData.length > 0 && (
            <Card className="p-5">
              <h3 className="mb-3 text-sm font-semibold text-white">Score Factor Breakdown</h3>
              <div className="h-56">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={chartData} barSize={28}>
                    <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="name" stroke="#64748b" fontSize={11} />
                    <YAxis stroke="#64748b" fontSize={11} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0f141c', borderColor: '#334155', fontSize: '12px' }}
                    />
                    <Bar dataKey="memory_headroom" stackId="s" fill="#10b981" name="Memory Headroom" />
                    <Bar dataKey="cpu_headroom" stackId="s" fill="#22d3ee" name="CPU Headroom" />
                    <Bar dataKey="model_cache_hit" stackId="s" fill="#8b5cf6" name="Model Cache Hit" />
                    <Bar dataKey="artifact_cache_hit" stackId="s" fill="#f59e0b" name="Artifact Cache" />
                    <Bar dataKey="cpu_capacity" stackId="s" fill="#3b82f6" name="CPU Capacity" />
                    <Bar dataKey="queue_balance" stackId="s" fill="#ec4899" name="Queue Balance" />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>
          )}

          <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
            {result.candidates.map((c) => (
              <Card
                key={c.node_id}
                className={`p-4 ${c.eligible ? 'border-emerald-500/30' : 'border-rose-500/25 opacity-90'}`}
              >
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    {c.eligible ? (
                      <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                    ) : (
                      <XCircle className="h-4 w-4 text-rose-400" />
                    )}
                    <span className="text-xs font-semibold text-white">{c.display_name}</span>
                  </div>
                  <span className="font-mono text-xs tabular-nums text-cyan-300">
                    score {c.total_score.toFixed(3)}
                  </span>
                </div>
                <div className="mt-2 flex flex-wrap gap-3 text-[11px] text-slate-400 tabular-nums">
                  <span>safe free: {c.effective_free_ram_mb.toFixed(0)} MB</span>
                  <span>margin: {c.safety_margin_mb.toFixed(0)} MB</span>
                  <span>reserved: {c.reserved_ram_mb.toFixed(0)} MB</span>
                  <span>model hit: {c.model_cache_hit ? 'yes' : 'no'}</span>
                </div>
                {c.rejection_reasons.length > 0 && (
                  <ul className="mt-2 space-y-1 rounded border border-rose-500/20 bg-rose-500/8 p-2 text-[11px] text-rose-200">
                    {c.rejection_reasons.map((r, i) => (
                      <li key={i}>• {r}</li>
                    ))}
                  </ul>
                )}
              </Card>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
