import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Cpu, Layers, Network, TrendingDown } from 'lucide-react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Badge, Card, statusVariant } from '../components/ui';
import { apiFetch, formatBytes } from '../lib/api';

interface LossPoint {
  step: number;
  loss: number;
  tokens_per_sec?: number;
}

interface StageMetric {
  step: number;
  stage_idx: number;
  node_id: string;
  direction: string;
  compute_ms: number;
  comm_ms: number;
  bytes_sent: number;
  bytes_recv: number;
  rss_mb: number;
  cpu_percent: number;
  thermal_pressure: string | null;
}

interface TrainingRun {
  run_id: string;
  title: string;
  mode: string;
  model_name: string;
  status: string;
  current_step: number;
  total_steps: number;
  train_losses: LossPoint[];
  val_losses: LossPoint[];
  checkpoint_hashes: Record<string, string>;
  summary: Record<string, unknown>;
  config: Record<string, unknown>;
  error_message: string | null;
  stage_metrics: StageMetric[];
}

export function TrainingPage() {
  const [selectedId, setSelectedId] = useState<string>('');
  const { data: runs = [] } = useQuery({
    queryKey: ['training-runs'],
    queryFn: () => apiFetch<TrainingRun[]>('/training/runs'),
    refetchInterval: 3000,
  });

  const activeId = selectedId || runs[0]?.run_id || '';
  const { data: detail } = useQuery({
    queryKey: ['training-run', activeId],
    queryFn: () => apiFetch<TrainingRun>(`/training/runs/${activeId}`),
    enabled: Boolean(activeId),
    refetchInterval: 3000,
  });

  const lossData = (detail?.train_losses ?? []).map((p) => {
    const valMatch = detail?.val_losses.find((v) => v.step === p.step || v.step === p.step + 1);
    return {
      step: `s${p.step + 1}`,
      trainLoss: Number(p.loss.toFixed(4)),
      valLoss: valMatch ? Number(valMatch.loss.toFixed(4)) : null,
      tps: p.tokens_per_sec ? Number(p.tokens_per_sec.toFixed(2)) : null,
    };
  });

  // Aggregate per-stage stats
  const stageStats: Record<
    number,
    { computeMs: number; commMs: number; sent: number; recv: number; peakRss: number; thermal: string | null; count: number }
  > = {};
  for (const m of detail?.stage_metrics ?? []) {
    if (m.direction === 'val') continue;
    const s = (stageStats[m.stage_idx] ??= {
      computeMs: 0,
      commMs: 0,
      sent: 0,
      recv: 0,
      peakRss: 0,
      thermal: null,
      count: 0,
    });
    s.computeMs += m.compute_ms;
    s.commMs += m.comm_ms;
    s.sent += m.bytes_sent;
    s.recv += m.bytes_recv;
    s.peakRss = Math.max(s.peakRss, m.rss_mb);
    if (m.thermal_pressure) s.thermal = m.thermal_pressure;
    s.count += 1;
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-white">Distributed Qwen3-8B Training</h2>
          <p className="text-xs text-slate-400">
            Pipeline-parallel QLoRA over real GGUF v3 Q4_K/Q6_K layer shards and authenticated TLS activation/gradient relays.
          </p>
        </div>
        <select
          value={activeId}
          onChange={(e) => setSelectedId(e.target.value)}
          className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-100"
        >
          {runs.length === 0 ? (
            <option value="">No training runs yet</option>
          ) : (
            runs.map((r) => (
              <option key={r.run_id} value={r.run_id}>
                {r.title} ({r.status})
              </option>
            ))
          )}
        </select>
      </div>

      {!detail ? (
        <Card className="p-10 text-center text-xs text-slate-500">
          No training runs recorded yet. Launch a Mac-only or 3-node pipeline QLoRA run to inspect live loss and stage telemetry.
        </Card>
      ) : (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <Card className="p-4">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Run Status</span>
                <Cpu className="h-4 w-4 text-cyan-400" />
              </div>
              <div className="mt-2 flex items-center gap-2">
                <Badge variant={statusVariant(detail.status)}>{detail.status}</Badge>
                <span className="font-mono text-xs text-slate-300">{detail.mode}</span>
              </div>
              <div className="mt-2 font-mono text-[11px] text-slate-500">
                {detail.run_id} · {detail.model_name}
              </div>
            </Card>
            <Card className="p-4">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Step Progress</span>
                <Layers className="h-4 w-4 text-emerald-400" />
              </div>
              <div className="mt-2 font-mono text-xl font-semibold tabular-nums text-white">
                {detail.current_step} / {detail.total_steps}
              </div>
              <div className="mt-2 text-[11px] text-slate-400">
                LoRA r={String(detail.config.lora_rank ?? 8)} · seq={String(detail.config.seq_len ?? 64)}
              </div>
            </Card>
            <Card className="p-4">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Latest Loss</span>
                <TrendingDown className="h-4 w-4 text-violet-400" />
              </div>
              <div className="mt-2 font-mono text-xl font-semibold tabular-nums text-white">
                {detail.train_losses.at(-1)?.loss.toFixed(4) ?? '—'}
              </div>
              <div className="mt-2 text-[11px] text-slate-400 tabular-nums">
                val start: {detail.val_losses[0]?.loss.toFixed(4) ?? '—'} → end:{' '}
                {detail.val_losses.at(-1)?.loss.toFixed(4) ?? '—'}
              </div>
            </Card>
            <Card className="p-4">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Checkpoints Saved</span>
                <Network className="h-4 w-4 text-amber-400" />
              </div>
              <div className="mt-2 font-mono text-xl font-semibold tabular-nums text-white">
                {Object.keys(detail.checkpoint_hashes).length}
              </div>
              <div className="mt-2 truncate font-mono text-[10px] text-slate-500">
                {Object.values(detail.checkpoint_hashes)[0]?.slice(0, 18) ?? 'pending'}
              </div>
            </Card>
          </div>

          {detail.error_message && (
            <Card className="border-rose-500/35 bg-rose-500/10 p-4 text-xs text-rose-200">
              {detail.error_message}
            </Card>
          )}

          <Card className="p-5">
            <h3 className="mb-3 text-sm font-semibold text-white">Training Loss Curve</h3>
            {lossData.length === 0 ? (
              <div className="flex h-56 items-center justify-center rounded-lg border border-dashed border-slate-800 text-xs text-slate-500">
                Waiting for first step loss…
              </div>
            ) : (
              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={lossData}>
                    <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="step" stroke="#64748b" fontSize={11} />
                    <YAxis stroke="#64748b" fontSize={11} domain={['auto', 'auto']} />
                    <Tooltip
                      contentStyle={{ backgroundColor: '#0f141c', borderColor: '#334155', fontSize: '12px' }}
                    />
                    <Legend wrapperStyle={{ fontSize: '11px' }} />
                    <Line type="monotone" dataKey="trainLoss" stroke="#22d3ee" strokeWidth={2} name="Train CE Loss" />
                    <Line type="monotone" dataKey="valLoss" stroke="#10b981" strokeWidth={2} connectNulls name="Val CE Loss" />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            )}
          </Card>

          <Card className="overflow-hidden">
            <div className="border-b border-slate-800/80 px-5 py-3.5 text-sm font-semibold text-white">
              Per-Stage Pipeline Telemetry
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-slate-800/80 bg-[#0b1017] text-[11px] uppercase text-slate-500">
                  <tr>
                    <th className="px-5 py-2.5">Stage</th>
                    <th className="px-4 py-2.5">Compute Total</th>
                    <th className="px-4 py-2.5">TLS Relay Comm</th>
                    <th className="px-4 py-2.5">Sent / Recv</th>
                    <th className="px-4 py-2.5">Peak RSS</th>
                    <th className="px-5 py-2.5">Thermal</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 font-mono tabular-nums">
                  {Object.entries(stageStats).map(([idx, s]) => (
                    <tr key={idx}>
                      <td className="px-5 py-3 text-cyan-200">Stage {idx}</td>
                      <td className="px-4 py-3 text-slate-200">{(s.computeMs / 1000).toFixed(2)}s</td>
                      <td className="px-4 py-3 text-amber-300">{(s.commMs / 1000).toFixed(2)}s</td>
                      <td className="px-4 py-3 text-slate-300">
                        {formatBytes(s.sent)} / {formatBytes(s.recv)}
                      </td>
                      <td className="px-4 py-3 text-emerald-300">{s.peakRss.toFixed(0)} MB</td>
                      <td className="px-5 py-3 text-slate-400">{s.thermal ?? 'n/a'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>
        </>
      )}
    </div>
  );
}
