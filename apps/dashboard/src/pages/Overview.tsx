import { useQuery } from '@tanstack/react-query';
import {
  Activity,
  Cpu,
  HardDrive,
  Layers,
  Server,
  ShieldAlert,
  Sparkles,
  Zap,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Badge, Card, statusVariant } from '../components/ui';
import { apiFetch, formatAge, formatBytes } from '../lib/api';
import type { ClusterOverview, JobSummary, NodeSummary } from '../types';

export function OverviewPage({ onNavigate }: { onNavigate: (tab: string) => void }) {
  const { data: overview } = useQuery({
    queryKey: ['overview'],
    queryFn: () => apiFetch<ClusterOverview>('/cluster/overview'),
    refetchInterval: 4000,
  });
  const { data: nodes = [] } = useQuery({
    queryKey: ['nodes'],
    queryFn: () => apiFetch<NodeSummary[]>('/nodes'),
    refetchInterval: 4000,
  });
  const { data: jobs = [] } = useQuery({
    queryKey: ['jobs'],
    queryFn: () => apiFetch<JobSummary[]>('/jobs?limit=8'),
    refetchInterval: 4000,
  });

  const ramChartData = nodes.map((n) => ({
    name: n.display_name,
    usedGB: Number(((n.total_ram_bytes - n.available_ram_bytes) / 1024 ** 3).toFixed(2)),
    reservedGB: Number((n.reserved_ram_bytes / 1024 ** 3).toFixed(2)),
    freeGB: Number(
      Math.max(0, (n.available_ram_bytes - n.reserved_ram_bytes) / 1024 ** 3).toFixed(2)
    ),
    cpuPct: Number(n.cpu_percent.toFixed(1)),
  }));

  return (
    <div className="space-y-6">
      {/* Banner */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-800/80 bg-gradient-to-r from-[#0f1722] via-[#101824] to-[#0d1920] px-5 py-4">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-cyan-500/30 bg-cyan-500/10 text-cyan-300">
            <Activity className="h-5 w-5" />
          </div>
          <div>
            <div className="flex items-center gap-2.5">
              <h2 className="text-sm font-semibold text-white">Cluster Control Plane</h2>
              <Badge variant={statusVariant(overview?.cluster_status ?? 'empty')}>
                <span className="h-1.5 w-1.5 rounded-full bg-current" />
                {(overview?.cluster_status ?? 'loading').toUpperCase()}
              </Badge>
            </div>
            <p className="mt-0.5 text-xs text-slate-400">
              {overview?.ai_available
                ? `Local AI online (${overview.ai_provider} · ${overview.default_model}${overview.default_model_available ? '' : ' missing'})`
                : 'Local AI offline — deterministic scheduling and CPU workloads remain active'}
            </p>
          </div>
        </div>
        <div className="flex items-center gap-2 rounded-lg border border-amber-500/25 bg-amber-500/8 px-3 py-1.5 text-[11px] text-amber-200/90">
          <ShieldAlert className="h-3.5 w-3.5 shrink-0 text-amber-400" />
          <span>Separate physical RAM pools — NOT unified contiguous memory</span>
        </div>
      </div>

      {/* KPI Tiles */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Card className="p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Online Nodes</span>
            <Server className="h-4 w-4 text-cyan-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2 tabular-nums">
            <span className="text-2xl font-semibold text-white">{overview?.online_nodes ?? 0}</span>
            <span className="text-xs text-slate-500">/ {overview?.total_nodes ?? 0} registered</span>
          </div>
          <div className="mt-2 flex gap-2 text-[11px] text-slate-400">
            <span className="text-amber-300">{overview?.degraded_nodes ?? 0} degraded</span>
            <span>·</span>
            <span className="text-rose-300">{overview?.offline_nodes ?? 0} offline</span>
          </div>
        </Card>

        <Card className="p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Compute Capacity</span>
            <Cpu className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2 tabular-nums">
            <span className="text-2xl font-semibold text-white">
              {overview?.total_logical_cores ?? 0}
            </span>
            <span className="text-xs text-slate-500">logical cores</span>
          </div>
          <div className="mt-2 text-[11px] text-slate-400 tabular-nums">
            {overview?.gpu_nodes ?? 0} GPU node(s) · {overview?.metal_capable_nodes ?? 0} Metal ·{' '}
            {overview?.cuda_capable_nodes ?? 0} CUDA
          </div>
        </Card>

        <Card className="p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Independent Physical RAM</span>
            <Layers className="h-4 w-4 text-amber-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2 tabular-nums">
            <span className="text-2xl font-semibold text-white">
              {formatBytes(overview?.available_ram_bytes_online ?? 0)}
            </span>
            <span className="text-xs text-slate-500">avail online</span>
          </div>
          <div className="mt-2 text-[11px] text-slate-400 tabular-nums">
            {formatBytes(overview?.total_physical_ram_bytes ?? 0)} aggregate ·{' '}
            {formatBytes(overview?.reserved_ram_bytes_online ?? 0)} reserved
          </div>
        </Card>

        <Card className="p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Job Throughput</span>
            <Zap className="h-4 w-4 text-violet-400" />
          </div>
          <div className="mt-2 flex items-baseline gap-2 tabular-nums">
            <span className="text-2xl font-semibold text-white">{overview?.running_jobs ?? 0}</span>
            <span className="text-xs text-slate-500">running · {overview?.queued_jobs ?? 0} queued</span>
          </div>
          <div className="mt-2 text-[11px] text-slate-400 tabular-nums">
            {overview?.completed_jobs ?? 0} done · {overview?.failed_jobs ?? 0} failed ·{' '}
            {overview?.throughput_jobs_per_min?.toFixed(2) ?? '0.00'}/m
          </div>
        </Card>
      </div>

      {/* Charts & Node Health */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-3">
        <Card className="p-5 xl:col-span-2">
          <div className="mb-4 flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-white">Per-Node Independent Memory Pools (GB)</h3>
              <p className="text-xs text-slate-400">
                Each bar represents a separate machine pool scheduled independently with safety margins.
              </p>
            </div>
            <HardDrive className="h-4 w-4 text-slate-500" />
          </div>
          {ramChartData.length === 0 ? (
            <div className="flex h-56 items-center justify-center rounded-lg border border-dashed border-slate-800 text-xs text-slate-500">
              No nodes registered yet. Open Nodes to generate an enrollment token.
            </div>
          ) : (
            <div className="h-56">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={ramChartData} barSize={32}>
                  <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="name" stroke="#64748b" fontSize={11} />
                  <YAxis stroke="#64748b" fontSize={11} unit="G" />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0f141c',
                      borderColor: '#334155',
                      borderRadius: '8px',
                      fontSize: '12px',
                    }}
                  />
                  <Bar dataKey="usedGB" stackId="a" fill="#475569" name="OS/App Used (GB)" />
                  <Bar dataKey="reservedGB" stackId="a" fill="#f59e0b" name="Job Reserved (GB)" />
                  <Bar dataKey="freeGB" stackId="a" fill="#10b981" name="Unreserved Free (GB)" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </Card>

        <Card className="p-5">
          <div className="mb-3 flex items-center justify-between">
            <h3 className="text-sm font-semibold text-white">Node Roster</h3>
            <button
              onClick={() => onNavigate('nodes')}
              className="cursor-pointer text-xs text-cyan-400 hover:text-cyan-300"
            >
              Manage →
            </button>
          </div>
          <div className="space-y-2.5">
            {nodes.length === 0 ? (
              <p className="py-8 text-center text-xs text-slate-500">No workers enrolled.</p>
            ) : (
              nodes.map((n) => (
                <div
                  key={n.node_id}
                  className="rounded-lg border border-slate-800/80 bg-[#0b1017] p-3"
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-medium text-white">{n.display_name}</span>
                    <Badge variant={statusVariant(n.status)}>{n.status}</Badge>
                  </div>
                  <div className="mt-1.5 flex items-center justify-between text-[11px] text-slate-400 tabular-nums">
                    <span>
                      {n.os_name}/{n.cpu_arch} · {n.logical_cores}c
                    </span>
                    <span>CPU {n.cpu_percent.toFixed(0)}%</span>
                  </div>
                  <div className="mt-1 flex items-center justify-between text-[11px] text-slate-500 tabular-nums">
                    <span>{formatBytes(n.available_ram_bytes)} avail</span>
                    <span>{formatAge(n.seconds_since_heartbeat)}</span>
                  </div>
                </div>
              ))
            )}
          </div>
        </Card>
      </div>

      {/* Recent Jobs */}
      <Card className="overflow-hidden">
        <div className="flex items-center justify-between border-b border-slate-800/80 px-5 py-3.5">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-cyan-400" />
            <h3 className="text-sm font-semibold text-white">Recent Cluster Jobs</h3>
          </div>
          <button
            onClick={() => onNavigate('jobs')}
            className="cursor-pointer text-xs text-cyan-400 hover:text-cyan-300"
          >
            View all →
          </button>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800/80 bg-[#0b1017] text-[11px] uppercase tracking-wider text-slate-500">
              <tr>
                <th className="px-5 py-2.5">Job</th>
                <th className="px-4 py-2.5">Workload</th>
                <th className="px-4 py-2.5">Status</th>
                <th className="px-4 py-2.5">Node</th>
                <th className="px-4 py-2.5 text-right">RAM Req</th>
                <th className="px-5 py-2.5 text-right">Duration</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {jobs.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-5 py-8 text-center text-slate-500">
                    No jobs submitted yet.
                  </td>
                </tr>
              ) : (
                jobs.map((j) => (
                  <tr key={j.job_id} className="hover:bg-slate-800/30">
                    <td className="px-5 py-3 font-medium text-slate-100">
                      {j.title}
                      <div className="font-mono text-[10px] text-slate-500">{j.job_id}</div>
                    </td>
                    <td className="px-4 py-3 font-mono text-[11px] text-slate-300">{j.task_type}</td>
                    <td className="px-4 py-3">
                      <Badge variant={statusVariant(j.status)}>{j.status}</Badge>
                    </td>
                    <td className="px-4 py-3 text-slate-300">{j.assigned_node_name ?? '—'}</td>
                    <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-300">
                      {j.estimated_ram_mb} MB
                    </td>
                    <td className="px-5 py-3 text-right font-mono tabular-nums text-slate-400">
                      {j.duration_sec !== null ? `${j.duration_sec.toFixed(2)}s` : '—'}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  );
}
