import React from 'react';
import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function Card({
  className,
  children,
}: {
  className?: string;
  children: React.ReactNode;
}) {
  return (
    <div
      className={cn(
        'rounded-xl border border-slate-800/90 bg-[#0f141c]/95 shadow-[0_1px_0_0_rgba(255,255,255,0.03)_inset] backdrop-blur-sm',
        className
      )}
    >
      {children}
    </div>
  );
}

export function Badge({
  variant = 'default',
  className,
  children,
}: {
  variant?: 'default' | 'success' | 'warning' | 'danger' | 'info' | 'muted';
  className?: string;
  children: React.ReactNode;
}) {
  const styles: Record<string, string> = {
    default: 'border-slate-700 bg-slate-800/80 text-slate-200',
    success: 'border-emerald-500/30 bg-emerald-500/12 text-emerald-300',
    warning: 'border-amber-500/30 bg-amber-500/12 text-amber-300',
    danger: 'border-rose-500/30 bg-rose-500/12 text-rose-300',
    info: 'border-cyan-500/30 bg-cyan-500/12 text-cyan-300',
    muted: 'border-slate-800 bg-slate-900/70 text-slate-400',
  };
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium tracking-wide',
        styles[variant],
        className
      )}
    >
      {children}
    </span>
  );
}

export function statusVariant(status: string): 'success' | 'warning' | 'danger' | 'info' | 'muted' {
  switch (status.toLowerCase()) {
    case 'healthy':
    case 'online':
    case 'idle':
    case 'completed':
      return 'success';
    case 'busy':
    case 'running':
    case 'assigned':
      return 'info';
    case 'degraded':
    case 'queued':
      return 'warning';
    case 'offline':
    case 'failed':
    case 'timed_out':
      return 'danger';
    default:
      return 'muted';
  }
}

export function Button({
  variant = 'secondary',
  size = 'md',
  className,
  ...props
}: React.ButtonHTMLAttributes<HTMLButtonElement> & {
  variant?: 'primary' | 'secondary' | 'danger' | 'ghost';
  size?: 'sm' | 'md';
}) {
  const styles = {
    primary:
      'bg-cyan-500 text-slate-950 hover:bg-cyan-400 border border-cyan-400/50 shadow-sm shadow-cyan-500/20',
    secondary:
      'bg-slate-800/90 text-slate-100 hover:bg-slate-700/90 border border-slate-700',
    danger:
      'bg-rose-500/15 text-rose-300 hover:bg-rose-500/25 border border-rose-500/35',
    ghost: 'bg-transparent text-slate-300 hover:bg-slate-800/70 border border-transparent',
  };
  const sizes = {
    sm: 'px-2.5 py-1.5 text-xs',
    md: 'px-3.5 py-2 text-xs',
  };
  return (
    <button
      {...props}
      className={cn(
        'inline-flex cursor-pointer items-center justify-center gap-1.5 rounded-lg font-medium transition disabled:cursor-not-allowed disabled:opacity-45',
        styles[variant],
        sizes[size],
        className
      )}
    />
  );
}
