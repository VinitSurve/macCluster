import { useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Box, CheckCircle2, Database, Download, RefreshCw, ShieldCheck, Upload } from 'lucide-react';
import { Badge, Button, Card } from '../components/ui';
import { apiFetch, formatBytes, getStoredToken } from '../lib/api';
import type { ArtifactMetadata, ModelRecordOut } from '../types';

async function downloadWithAuth(sha256: string, filename: string) {
  const token = getStoredToken();
  const resp = await fetch(`/api/v1/artifacts/${sha256}/download`, {
    headers: token ? { Authorization: `Bearer ${token}` } : {},
  });
  if (!resp.ok) throw new Error(`Download failed (${resp.status})`);
  const blob = await resp.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export function ArtifactsPage() {
  const qc = useQueryClient();
  const [uploadType, setUploadType] = useState('dataset');
  const [verifyMsg, setVerifyMsg] = useState<string | null>(null);

  const { data: models = [] } = useQuery({
    queryKey: ['models'],
    queryFn: () => apiFetch<ModelRecordOut[]>('/models'),
    refetchInterval: 8000,
  });

  const { data: artifacts = [] } = useQuery({
    queryKey: ['artifacts'],
    queryFn: () => apiFetch<ArtifactMetadata[]>('/artifacts'),
    refetchInterval: 8000,
  });

  const syncModels = useMutation({
    mutationFn: () => apiFetch('/models/sync-local', { method: 'POST' }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['models'] }),
  });

  const uploadFile = useMutation({
    mutationFn: (file: File) => {
      const form = new FormData();
      form.append('file', file);
      form.append('name', file.name);
      form.append('artifact_type', uploadType);
      return apiFetch<ArtifactMetadata>('/artifacts', { method: 'POST', body: form });
    },
    onSuccess: () => qc.invalidateQueries({ queryKey: ['artifacts'] }),
  });

  const verify = useMutation({
    mutationFn: (sha: string) =>
      apiFetch<{ sha256: string; integrity_ok: boolean }>(`/artifacts/${sha}/verify`, { method: 'POST' }),
    onSuccess: (res) =>
      setVerifyMsg(`${res.sha256.slice(0, 12)}… SHA-256 ${res.integrity_ok ? 'VERIFIED OK' : 'MISMATCH!'}`),
  });

  return (
    <div className="space-y-6">
      {/* Models Registry */}
      <Card className="overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 px-5 py-3.5">
          <div className="flex items-center gap-2">
            <Box className="h-4 w-4 text-violet-400" />
            <h2 className="text-sm font-semibold text-white">Logical Model Registry</h2>
          </div>
          <Button size="sm" variant="secondary" onClick={() => syncModels.mutate()} disabled={syncModels.isPending}>
            <RefreshCw className="h-3.5 w-3.5" />
            Sync Local Ollama
          </Button>
        </div>
        <div className="grid grid-cols-1 gap-3 p-5 md:grid-cols-2">
          {models.length === 0 ? (
            <p className="col-span-full py-6 text-center text-xs text-slate-500">
              No models registered. Click Sync Local Ollama to discover existing models (no downloads performed).
            </p>
          ) : (
            models.map((m) => (
              <div key={m.model_id} className="rounded-lg border border-slate-800 bg-[#0b1017] p-4">
                <div className="flex items-start justify-between">
                  <div>
                    <div className="font-mono text-sm font-semibold text-cyan-200">{m.logical_name}</div>
                    <div className="mt-0.5 text-[11px] text-slate-400">
                      {m.family ?? '—'} · {m.parameter_size ?? '—'} · min ~{(m.recommended_ram_mb / 1024).toFixed(1)} GB RAM
                    </div>
                  </div>
                  <div className="flex flex-wrap gap-1">
                    {m.capabilities.map((c) => (
                      <Badge key={c} variant="muted">{c}</Badge>
                    ))}
                  </div>
                </div>
                <div className="mt-3 space-y-1.5">
                  {m.variants.map((v) => (
                    <div
                      key={v.variant_id}
                      className="flex items-center justify-between rounded border border-slate-800/80 bg-slate-950/60 px-2.5 py-1.5 text-[11px]"
                    >
                      <span className="font-mono text-slate-300">
                        {v.model_format.toUpperCase()} · {v.quantization ?? '—'} · {v.runtime}
                      </span>
                      <span className="text-slate-400 tabular-nums">
                        {formatBytes(v.size_bytes)} · {v.available_on_nodes.length} node(s)
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            ))
          )}
        </div>
      </Card>

      {/* Artifacts Store */}
      <Card className="overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 px-5 py-3.5">
          <div className="flex items-center gap-2">
            <Database className="h-4 w-4 text-cyan-400" />
            <h2 className="text-sm font-semibold text-white">Content-Addressed Artifacts (SHA-256)</h2>
          </div>
          <div className="flex items-center gap-2">
            <select
              value={uploadType}
              onChange={(e) => setUploadType(e.target.value)}
              className="rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200"
            >
              <option value="dataset">dataset</option>
              <option value="model">model</option>
              <option value="checkpoint">checkpoint</option>
              <option value="job_output">job_output</option>
              <option value="log">log</option>
            </select>
            <label className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-cyan-400/50 bg-cyan-500 px-3 py-1.5 text-xs font-medium text-slate-950 hover:bg-cyan-400">
              <Upload className="h-3.5 w-3.5" />
              Upload
              <input
                type="file"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) uploadFile.mutate(f);
                  e.target.value = '';
                }}
              />
            </label>
          </div>
        </div>
        {verifyMsg && (
          <div className="flex items-center gap-2 border-b border-emerald-500/20 bg-emerald-500/10 px-5 py-2 text-xs text-emerald-200">
            <CheckCircle2 className="h-3.5 w-3.5" />
            {verifyMsg}
          </div>
        )}
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800/80 bg-[#0b1017] text-[11px] uppercase text-slate-500">
              <tr>
                <th className="px-5 py-2.5">Artifact</th>
                <th className="px-4 py-2.5">Type</th>
                <th className="px-4 py-2.5">SHA-256</th>
                <th className="px-4 py-2.5 text-right">Size</th>
                <th className="px-4 py-2.5 text-right">Cached</th>
                <th className="px-5 py-2.5 text-right">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60">
              {artifacts.length === 0 ? (
                <tr>
                  <td colSpan={6} className="px-5 py-8 text-center text-slate-500">
                    No artifacts uploaded yet.
                  </td>
                </tr>
              ) : (
                artifacts.map((a) => (
                  <tr key={a.sha256} className="hover:bg-slate-800/30">
                    <td className="px-5 py-3 font-medium text-slate-100">{a.name}</td>
                    <td className="px-4 py-3"><Badge variant="muted">{a.artifact_type}</Badge></td>
                    <td className="px-4 py-3 font-mono text-[11px] text-slate-400">{a.sha256.slice(0, 16)}…</td>
                    <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-300">
                      {formatBytes(a.size_bytes)}
                    </td>
                    <td className="px-4 py-3 text-right tabular-nums text-slate-400">
                      {a.present_on_nodes.length} node(s)
                    </td>
                    <td className="px-5 py-3 text-right">
                      <div className="inline-flex gap-1">
                        <Button size="sm" variant="secondary" onClick={() => verify.mutate(a.sha256)}>
                          <ShieldCheck className="h-3.5 w-3.5" /> Verify
                        </Button>
                        <Button
                          size="sm"
                          variant="secondary"
                          onClick={() => downloadWithAuth(a.sha256, a.name)}
                          title="Download artifact"
                        >
                          <Download className="h-3.5 w-3.5" />
                        </Button>
                      </div>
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
