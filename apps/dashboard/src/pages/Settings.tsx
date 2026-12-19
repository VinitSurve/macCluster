import { useEffect, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { Save, Shield } from 'lucide-react';
import { Button, Card } from '../components/ui';
import { apiFetch } from '../lib/api';
import type { SettingsPayload } from '../types';

export function SettingsPage() {
  const qc = useQueryClient();
  const { data } = useQuery({
    queryKey: ['settings'],
    queryFn: () => apiFetch<SettingsPayload>('/settings'),
  });
  const [form, setForm] = useState<SettingsPayload | null>(null);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);

  useEffect(() => {
    if (data && !form) setForm(data);
  }, [data, form]);

  const save = useMutation({
    mutationFn: (payload: SettingsPayload) =>
      apiFetch<SettingsPayload>('/settings', {
        method: 'PUT',
        body: JSON.stringify(payload),
      }),
    onSuccess: (updated) => {
      setForm(updated);
      setSavedMsg('Settings saved and applied.');
      qc.invalidateQueries({ queryKey: ['overview'] });
      qc.invalidateQueries({ queryKey: ['ai-status'] });
      setTimeout(() => setSavedMsg(null), 3000);
    },
  });

  if (!form) {
    return <p className="text-xs text-slate-500">Loading settings…</p>;
  }

  return (
    <div className="space-y-6">
      <Card className="p-5">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Shield className="h-4 w-4 text-cyan-400" />
            <h2 className="text-sm font-semibold text-white">Cluster, Scheduler & AI Configuration</h2>
          </div>
          <Button variant="primary" onClick={() => save.mutate(form)} disabled={save.isPending}>
            <Save className="h-3.5 w-3.5" />
            Save Settings
          </Button>
        </div>
        {savedMsg && <p className="mt-2 text-xs text-emerald-300">{savedMsg}</p>}

        <div className="mt-5 grid grid-cols-1 gap-4 md:grid-cols-3">
          <div>
            <label className="mb-1 block text-[11px] text-slate-400">Heartbeat Interval (s)</label>
            <input
              type="number"
              step="0.5"
              value={form.heartbeat_interval_sec}
              onChange={(e) => setForm({ ...form, heartbeat_interval_sec: Number(e.target.value) })}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-xs text-slate-100"
            />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-slate-400">Degraded After (s)</label>
            <input
              type="number"
              value={form.degraded_after_sec}
              onChange={(e) => setForm({ ...form, degraded_after_sec: Number(e.target.value) })}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-xs text-slate-100"
            />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-slate-400">Offline After (s)</label>
            <input
              type="number"
              value={form.offline_after_sec}
              onChange={(e) => setForm({ ...form, offline_after_sec: Number(e.target.value) })}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-xs text-slate-100"
            />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-slate-400">RAM Safety Margin (MB)</label>
            <input
              type="number"
              value={form.memory_safety_margin_mb}
              onChange={(e) => setForm({ ...form, memory_safety_margin_mb: Number(e.target.value) })}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-xs text-slate-100"
            />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-slate-400">RAM Safety Ratio (0.05–0.5)</label>
            <input
              type="number"
              step="0.01"
              value={form.memory_safety_ratio}
              onChange={(e) => setForm({ ...form, memory_safety_ratio: Number(e.target.value) })}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-xs text-slate-100"
            />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-slate-400">Min Disk Free (MB)</label>
            <input
              type="number"
              value={form.min_disk_free_mb}
              onChange={(e) => setForm({ ...form, min_disk_free_mb: Number(e.target.value) })}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-xs text-slate-100"
            />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-slate-400">AI Provider</label>
            <select
              value={form.ai_provider}
              onChange={(e) => setForm({ ...form, ai_provider: e.target.value })}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs text-slate-100"
            >
              <option value="ollama">ollama (local default)</option>
              <option value="offline">offline (disabled)</option>
            </select>
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-slate-400">Ollama Base URL</label>
            <input
              value={form.ollama_base_url}
              onChange={(e) => setForm({ ...form, ollama_base_url: e.target.value })}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-xs text-slate-100"
            />
          </div>
          <div>
            <label className="mb-1 block text-[11px] text-slate-400">Default Local Model</label>
            <input
              value={form.default_model}
              onChange={(e) => setForm({ ...form, default_model: e.target.value })}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 font-mono text-xs text-slate-100"
            />
          </div>
        </div>

        <h3 className="mt-6 text-xs font-semibold uppercase tracking-wider text-slate-400">
          Scheduler Scoring Weights
        </h3>
        <div className="mt-3 grid grid-cols-2 gap-3 md:grid-cols-4">
          {Object.entries(form.scheduler_weights).map(([key, val]) => (
            <div key={key}>
              <label className="mb-1 block font-mono text-[10px] text-slate-400">{key}</label>
              <input
                type="number"
                step="0.02"
                min="0"
                max="1"
                value={val}
                onChange={(e) =>
                  setForm({
                    ...form,
                    scheduler_weights: {
                      ...form.scheduler_weights,
                      [key]: Number(e.target.value),
                    },
                  })
                }
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 font-mono text-xs text-slate-100"
              />
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}
