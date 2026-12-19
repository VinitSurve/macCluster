import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Activity, ScrollText } from 'lucide-react';
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Card } from '../components/ui';
import { apiFetch, shortTime } from '../lib/api';
import type { AuditEventOut, MetricSample, NodeSummary } from '../types';

export function MonitoringPage() {
  const { data: nodes = [] } = useQuery({
    queryKey: ['nodes'],
    queryFn: () => apiFetch<NodeSummary[]>('/nodes'),
    refetchInterval: 5000,
  });
  const [selectedNode, setSelectedNode] = useState<string>('');
  const activeId = selectedNode || nodes[0]?.node_id || '';

  const { data: samples = [] } = useQuery({
    queryKey: ['metrics', activeId],
    queryFn: () => apiFetch<MetricSample[]>(`/nodes/${activeId}/metrics?limit=60`),
    enabled: Boolean(activeId),
    refetchInterval: 4000,
  });

  const { data: audit = [] } = useQuery({
    queryKey: ['audit'],
    queryFn: () => apiFetch<AuditEventOut[]>('/audit?limit=40'),
    refetchInterval: 5000,
  });

  const chartData = samples.map((s) => ({
    time: shortTime(s.ts),
    cpu: Number(s.cpu_percent.toFixed(1)),
    ram: Number(s.ram_percent.toFixed(1)),
  }));

  return (
    <div className="space-y-6">
      <Card className="p-5">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-emerald-400" />
            <h2 className="text-sm font-semibold text-white">Live Node Telemetry</h2>
          </div>
          <select
            value={activeId}
            onChange={(e) => setSelectedNode(e.target.value)}
            className="rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-200"
          >
            {nodes.length === 0 ? (
              <option value="">No nodes enrolled</option>
            ) : (
              nodes.map((n) => (
                <option key={n.node_id} value={n.node_id}>
                  {n.display_name} ({n.status})
                </option>
              ))
            )}
          </select>
        </div>
        {chartData.length === 0 ? (
          <div className="flex h-64 items-center justify-center rounded-lg border border-dashed border-slate-800 text-xs text-slate-500">
            Waiting for node heartbeat samples…
          </div>
        ) : (
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={chartData}>
                <defs>
                  <linearGradient id="cpuGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#22d3ee" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#22d3ee" stopOpacity={0} />
                  </linearGradient>
                  <linearGradient id="ramGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#10b981" stopOpacity={0.35} />
                    <stop offset="95%" stopColor="#10b981" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="time" stroke="#64748b" fontSize={10} />
                <YAxis domain={[0, 100]} stroke="#64748b" fontSize={11} unit="%" />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0f141c', borderColor: '#334155', fontSize: '12px' }}
                />
                <Area type="monotone" dataKey="cpu" stroke="#22d3ee" fill="url(#cpuGrad)" name="CPU %" />
                <Area type="monotone" dataKey="ram" stroke="#10b981" fill="url(#ramGrad)" name="RAM %" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        )}
      </Card>

      <Card className="overflow-hidden">
        <div className="flex items-center gap-2 border-b border-slate-800/80 px-5 py-3.5">
          <ScrollText className="h-4 w-4 text-slate-400" />
          <h3 className="text-sm font-semibold text-white">Security & Lifecycle Audit Log</h3>
        </div>
        <div className="max-h-80 divide-y divide-slate-800/60 overflow-auto font-mono text-[11px]">
          {audit.map((ev) => (
            <div key={ev.event_id} className="flex flex-wrap items-center gap-3 px-5 py-2.5">
              <span className="text-slate-500">{shortTime(ev.ts)}</span>
              <span className="text-cyan-300">{ev.action}</span>
              <span className="text-slate-400">{ev.actor}</span>
              {ev.resource_id && <span className="text-slate-500">{ev.resource_id.slice(0, 16)}</span>}
              <span className="truncate text-slate-500">{JSON.stringify(ev.details)}</span>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}
