import { useEffect, useState } from 'react';
import { useQueryClient } from '@tanstack/react-query';
import {
  Activity,
  Bot,
  Compass,
  Cpu,
  Database,
  LayoutDashboard,
  Lock,
  LogOut,
  PlaySquare,
  Server,
  Settings,
  Wifi,
  WifiOff,
} from 'lucide-react';
import { Badge, Button, Card } from './components/ui';
import { apiFetch, getStoredToken, setStoredToken } from './lib/api';
import { AiStudioPage } from './pages/AiStudio';
import { ArtifactsPage } from './pages/Artifacts';
import { JobsPage } from './pages/Jobs';
import { MonitoringPage } from './pages/Monitoring';
import { NodesPage } from './pages/Nodes';
import { OverviewPage } from './pages/Overview';
import { SchedulerPage } from './pages/Scheduler';
import { SettingsPage } from './pages/Settings';
import { TrainingPage } from './pages/Training';

const NAV = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'nodes', label: 'Nodes', icon: Server },
  { id: 'jobs', label: 'Jobs', icon: PlaySquare },
  { id: 'scheduler', label: 'Scheduler', icon: Compass },
  { id: 'ai', label: 'AI Studio', icon: Bot },
  { id: 'training', label: 'Training', icon: Cpu },
  { id: 'artifacts', label: 'Models & Artifacts', icon: Database },
  { id: 'monitoring', label: 'Monitoring', icon: Activity },
  { id: 'settings', label: 'Settings', icon: Settings },
] as const;

export function App() {
  const qc = useQueryClient();
  const [token, setToken] = useState(getStoredToken);
  const [tokenInput, setTokenInput] = useState('');
  const [authError, setAuthError] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<string>('overview');
  const [wsConnected, setWsConnected] = useState(false);

  // Live authenticated WebSocket invalidating React Query caches immediately on cluster events
  useEffect(() => {
    if (!token) {
      setWsConnected(false);
      return;
    }
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${proto}//${window.location.host}/ws`);
    ws.onopen = () => {
      ws.send(JSON.stringify({ type: 'auth', token }));
    };
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data);
        if (msg.event === 'connected') {
          setWsConnected(true);
        } else if (msg.event?.startsWith('node.')) {
          qc.invalidateQueries({ queryKey: ['nodes'] });
          qc.invalidateQueries({ queryKey: ['overview'] });
        } else if (msg.event?.startsWith('job.')) {
          qc.invalidateQueries({ queryKey: ['jobs'] });
          qc.invalidateQueries({ queryKey: ['overview'] });
        } else if (msg.event?.startsWith('artifact.')) {
          qc.invalidateQueries({ queryKey: ['artifacts'] });
        }
      } catch {
        // ignore malformed frames
      }
    };
    ws.onclose = () => setWsConnected(false);
    ws.onerror = () => setWsConnected(false);
    return () => ws.close();
  }, [token, qc]);

  async function handleSignIn(e: React.FormEvent) {
    e.preventDefault();
    setAuthError(null);
    const candidate = tokenInput.trim();
    if (!candidate) return;
    setStoredToken(candidate);
    try {
      await apiFetch('/cluster/overview');
      setToken(candidate);
      setTokenInput('');
    } catch (err) {
      setStoredToken('');
      setAuthError(err instanceof Error ? err.message : 'Authentication failed');
    }
  }

  if (!token) {
    return (
      <div className="flex min-h-screen items-center justify-center p-6">
        <Card className="w-full max-w-md border-slate-800 p-7">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-cyan-500/35 bg-cyan-500/12 text-cyan-300">
              <Cpu className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-semibold text-white">MacCluster AI</h1>
              <p className="text-xs text-slate-400">Heterogeneous Distributed Compute Platform</p>
            </div>
          </div>
          <form onSubmit={handleSignIn} className="mt-6 space-y-4">
            <div>
              <label className="mb-1.5 flex items-center gap-1.5 text-xs font-medium text-slate-300">
                <Lock className="h-3.5 w-3.5 text-slate-500" />
                Coordinator Admin Token
              </label>
              <input
                type="password"
                value={tokenInput}
                onChange={(e) => setTokenInput(e.target.value)}
                placeholder="mca_…"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2.5 font-mono text-xs text-slate-100 outline-none focus:border-cyan-500"
              />
              <p className="mt-2 text-[11px] leading-relaxed text-slate-500">
                Stored locally on first boot at{' '}
                <code className="text-slate-300">~/.maccluster/coordinator/admin.token</code> (mode 0600).
                Token stays in browser sessionStorage only.
              </p>
            </div>
            {authError && <p className="text-xs text-rose-400">{authError}</p>}
            <Button type="submit" variant="primary" className="w-full py-2.5">
              Connect to Control Plane
            </Button>
          </form>
        </Card>
      </div>
    );
  }

  return (
    <div className="flex min-h-screen">
      {/* Sidebar */}
      <aside className="sticky top-0 flex h-screen w-60 shrink-0 flex-col border-r border-slate-800/80 bg-[#0b0f16]/95 p-4">
        <div className="flex items-center gap-2.5 px-2 py-1">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-cyan-500/35 bg-cyan-500/12 text-cyan-300">
            <Cpu className="h-4 w-4" />
          </div>
          <div>
            <div className="text-sm font-semibold tracking-tight text-white">MacCluster AI</div>
            <div className="font-mono text-[10px] text-slate-500">control-plane v0.1</div>
          </div>
        </div>

        <nav className="mt-6 flex-1 space-y-1">
          {NAV.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`flex w-full cursor-pointer items-center gap-2.5 rounded-lg px-3 py-2 text-xs font-medium transition ${
                  active
                    ? 'border border-cyan-500/30 bg-cyan-500/12 text-cyan-200'
                    : 'border border-transparent text-slate-400 hover:bg-slate-800/60 hover:text-slate-100'
                }`}
              >
                <Icon className="h-4 w-4" />
                {item.label}
              </button>
            );
          })}
        </nav>

        <div className="space-y-2 border-t border-slate-800/80 pt-3">
          <div className="flex items-center justify-between px-2 text-[11px]">
            <span className="text-slate-500">Live Stream</span>
            <Badge variant={wsConnected ? 'success' : 'warning'}>
              {wsConnected ? <Wifi className="h-3 w-3" /> : <WifiOff className="h-3 w-3" />}
              {wsConnected ? 'WS' : 'Poll'}
            </Badge>
          </div>
          <Button
            variant="ghost"
            size="sm"
            className="w-full justify-start text-slate-400"
            onClick={() => {
              setStoredToken('');
              setToken('');
            }}
          >
            <LogOut className="h-3.5 w-3.5" />
            Sign Out
          </Button>
        </div>
      </aside>

      {/* Main Content */}
      <main className="min-w-0 flex-1 p-6 lg:p-8">
        <div className="mx-auto max-w-7xl">
          {activeTab === 'overview' && <OverviewPage onNavigate={setActiveTab} />}
          {activeTab === 'nodes' && <NodesPage />}
          {activeTab === 'jobs' && <JobsPage />}
          {activeTab === 'scheduler' && <SchedulerPage />}
          {activeTab === 'ai' && <AiStudioPage />}
          {activeTab === 'training' && <TrainingPage />}
          {activeTab === 'artifacts' && <ArtifactsPage />}
          {activeTab === 'monitoring' && <MonitoringPage />}
          {activeTab === 'settings' && <SettingsPage />}
        </div>
      </main>
    </div>
  );
}
export default App;
