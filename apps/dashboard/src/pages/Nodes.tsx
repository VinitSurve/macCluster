import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Copy, KeyRound, PauseCircle, PlayCircle, Server, ShieldOff, X } from 'lucide-react';
import { Badge, Button, Card, statusVariant } from '../components/ui';
import { apiFetch, formatAge, formatBytes } from '../lib/api';
import type { EnrollmentTokenCreated, NodeSummary } from '../types';

export function NodesPage() {
  const qc = useQueryClient();
  const { data: nodes = [], isLoading } = useQuery({
    queryKey: ['nodes'],
    queryFn: () => apiFetch<NodeSummary[]>('/nodes'),
    refetchInterval: 3000,
  });

  const [tokenModal, setTokenModal] = useState<EnrollmentTokenCreated | null>(null);
  const [label, setLabel] = useState('windows-worker');
  const [maxUses, setMaxUses] = useState(2);

  const createToken = useMutation({
    mutationFn: () =>
      apiFetch<EnrollmentTokenCreated>('/nodes/enrollment-tokens', {
        method: 'POST',
        body: JSON.stringify({ label, expires_in_minutes: 60, max_uses: maxUses }),
      }),
    onSuccess: (data) => setTokenModal(data),
  });

  const toggleScheduling = useMutation({
    mutationFn: ({ nodeId, enabled }: { nodeId: string; enabled: boolean }) =>
      apiFetch(`/nodes/${nodeId}`, {
        method: 'PATCH',
        body: JSON.stringify({ scheduling_enabled: enabled }),
      }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['nodes'] }),
  });

  const renameNode = useMutation({
    mutationFn: ({ nodeId, name }: { nodeId: string; name: string }) =>
      apiFetch(`/nodes/${nodeId}`, {
        method: 'PATCH',
        body: JSON.stringify({ display_name: name }),
      }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['nodes'] }),
  });

  const revokeNode = useMutation({
    mutationFn: (nodeId: string) => apiFetch(`/nodes/${nodeId}/revoke`, { method: 'POST' }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['nodes'] }),
  });

  const coordOrigin = window.location.origin;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-white">Cluster Nodes</h2>
          <p className="text-xs text-slate-400">
            Hardware inventory, runtime capabilities, heartbeat health, and enrollment control.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <input
            value={label}
            onChange={(e) => setLabel(e.target.value)}
            placeholder="Token label"
            className="w-36 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-100 outline-none focus:border-cyan-500"
          />
          <input
            type="number"
            min={1}
            max={20}
            value={maxUses}
            onChange={(e) => setMaxUses(Number(e.target.value))}
            className="w-16 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1.5 text-xs text-slate-100 outline-none focus:border-cyan-500"
            title="Max uses"
          />
          <Button variant="primary" onClick={() => createToken.mutate()} disabled={createToken.isPending}>
            <KeyRound className="h-3.5 w-3.5" />
            New Enrollment Token
          </Button>
        </div>
      </div>

      {tokenModal && (
        <Card className="border-cyan-500/40 bg-[#0d1622] p-5">
          <div className="flex items-start justify-between gap-3">
            <div>
              <h3 className="text-sm font-semibold text-cyan-200">
                Enrollment Token Created (shown once)
              </h3>
              <p className="mt-1 text-xs text-slate-400">
                Label: <span className="text-slate-200">{tokenModal.label}</span> · Max uses:{' '}
                {tokenModal.max_uses} · Expires: {new Date(tokenModal.expires_at).toLocaleTimeString()}
              </p>
            </div>
            <button onClick={() => setTokenModal(null)} className="cursor-pointer text-slate-400 hover:text-white">
              <X className="h-4 w-4" />
            </button>
          </div>
          <div className="mt-3 flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-xs text-emerald-300">
            <span className="truncate">{tokenModal.token}</span>
            <Button
              size="sm"
              variant="ghost"
              onClick={() => navigator.clipboard.writeText(tokenModal.token)}
            >
              <Copy className="h-3.5 w-3.5" />
              Copy
            </Button>
          </div>
          <div className="mt-4 grid grid-cols-1 gap-3 lg:grid-cols-2">
            <div>
              <div className="mb-1 text-[11px] font-medium text-slate-400">macOS / Linux Worker</div>
              <pre className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-[11px] text-slate-300">
{`MACCLUSTER_ENROLLMENT_TOKEN="${tokenModal.token}" \\
  uv run maccluster-worker --coordinator-url ${coordOrigin} enroll
uv run maccluster-worker run`}
              </pre>
            </div>
            <div>
              <div className="mb-1 text-[11px] font-medium text-slate-400">Windows PowerShell Worker</div>
              <pre className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-950 p-3 font-mono text-[11px] text-slate-300">
{`.\\deployment\\windows\\register-worker.ps1 \`
  -CoordinatorUrl "${coordOrigin}" \`
  -EnrollmentToken "${tokenModal.token}"
.\\deployment\\windows\\start-worker.ps1`}
              </pre>
            </div>
          </div>
        </Card>
      )}

      {isLoading ? (
        <p className="text-xs text-slate-500">Loading nodes…</p>
      ) : nodes.length === 0 ? (
        <Card className="p-10 text-center">
          <Server className="mx-auto h-8 w-8 text-slate-600" />
          <p className="mt-3 text-sm font-medium text-slate-300">No cluster nodes enrolled</p>
          <p className="mt-1 text-xs text-slate-500">
            Generate an enrollment token above and start the worker agent on your Mac and Windows machines.
          </p>
        </Card>
      ) : (
        <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
          {nodes.map((n) => {
            const availGB = n.available_ram_bytes / 1024 ** 3;
            const totalGB = n.total_ram_bytes / 1024 ** 3;
            const reservedGB = n.reserved_ram_bytes / 1024 ** 3;
            return (
              <Card key={n.node_id} className="p-5">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-2">
                      <h3 className="text-sm font-semibold text-white">{n.display_name}</h3>
                      <Badge variant={statusVariant(n.status)}>{n.status}</Badge>
                      {n.revoked && <Badge variant="danger">revoked</Badge>}
                    </div>
                    <p className="mt-0.5 font-mono text-[11px] text-slate-500">
                      {n.hostname} · {n.node_id}
                    </p>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <Button
                      size="sm"
                      variant="secondary"
                      onClick={() => {
                        const next = window.prompt('New display name', n.display_name);
                        if (next && next.trim()) renameNode.mutate({ nodeId: n.node_id, name: next.trim() });
                      }}
                    >
                      Rename
                    </Button>
                    {!n.revoked && (
                      <Button
                        size="sm"
                        variant="secondary"
                        onClick={() =>
                          toggleScheduling.mutate({
                            nodeId: n.node_id,
                            enabled: !n.scheduling_enabled,
                          })
                        }
                      >
                        {n.scheduling_enabled ? (
                          <>
                            <PauseCircle className="h-3.5 w-3.5" /> Drain
                          </>
                        ) : (
                          <>
                            <PlayCircle className="h-3.5 w-3.5" /> Enable
                          </>
                        )}
                      </Button>
                    )}
                    {!n.revoked && (
                      <Button
                        size="sm"
                        variant="danger"
                        onClick={() => {
                          if (window.confirm(`Revoke enrollment for ${n.display_name}?`)) {
                            revokeNode.mutate(n.node_id);
                          }
                        }}
                      >
                        <ShieldOff className="h-3.5 w-3.5" /> Revoke
                      </Button>
                    )}
                  </div>
                </div>

                <div className="mt-4 grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
                  <div className="rounded-lg border border-slate-800 bg-[#0b1017] p-2.5">
                    <div className="text-[10px] uppercase text-slate-500">OS / Arch</div>
                    <div className="mt-1 font-medium text-slate-200">
                      {n.os_name} {n.os_version}
                    </div>
                    <div className="font-mono text-[10px] text-slate-400">{n.cpu_arch}</div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-[#0b1017] p-2.5">
                    <div className="text-[10px] uppercase text-slate-500">CPU Load</div>
                    <div className="mt-1 font-mono font-medium tabular-nums text-cyan-300">
                      {n.cpu_percent.toFixed(1)}%
                    </div>
                    <div className="text-[10px] text-slate-400">
                      {n.physical_cores ?? n.logical_cores}p / {n.logical_cores}l cores
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-[#0b1017] p-2.5">
                    <div className="text-[10px] uppercase text-slate-500">RAM Pool</div>
                    <div className="mt-1 font-mono font-medium tabular-nums text-emerald-300">
                      {availGB.toFixed(1)} / {totalGB.toFixed(1)} GB
                    </div>
                    <div className="text-[10px] text-amber-300/80 tabular-nums">
                      {reservedGB.toFixed(2)} GB reserved
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-[#0b1017] p-2.5">
                    <div className="text-[10px] uppercase text-slate-500">Heartbeat</div>
                    <div className="mt-1 font-medium tabular-nums text-slate-200">
                      {formatAge(n.seconds_since_heartbeat)}
                    </div>
                    <div className="text-[10px] text-slate-400 tabular-nums">
                      {formatBytes(n.disk_available_bytes)} free
                    </div>
                  </div>
                </div>

                <div className="mt-3 text-[11px] text-slate-400">
                  <span className="text-slate-500">CPU:</span> {n.cpu_model}
                </div>
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {n.gpus.map((g, i) => (
                    <Badge key={i} variant={g.supports_metal || g.supports_cuda ? 'info' : 'muted'}>
                      {g.name}
                      {g.supports_metal ? ' · Metal' : g.supports_cuda ? ' · CUDA' : ' · CPU-first'}
                    </Badge>
                  ))}
                  {n.runtimes
                    .filter((r) => r.available)
                    .map((r) => (
                      <Badge key={r.name} variant="success">
                        {r.name}
                        {r.version ? ` ${r.version}` : ''}
                      </Badge>
                    ))}
                </div>
                {n.local_models.length > 0 && (
                  <div className="mt-3 flex flex-wrap items-center gap-1.5 border-t border-slate-800/80 pt-2.5">
                    <span className="text-[10px] uppercase tracking-wide text-slate-500">
                      Local Models:
                    </span>
                    {n.local_models.map((m) => (
                      <span
                        key={m.name}
                        className="rounded border border-slate-700 bg-slate-900 px-2 py-0.5 font-mono text-[10px] text-cyan-200"
                      >
                        {m.name}
                      </span>
                    ))}
                  </div>
                )}
              </Card>
            );
          })}
        </div>
      )}
    </div>
  );
}
