import React from 'react';
import {
  AlertTriangle,
  Clock,
  Database,
  Loader2,
  RefreshCw,
  Wifi,
  WifiOff,
} from 'lucide-react';
import {
  HEALTH_STATES,
  formatHealthTimestamp,
  formatUptime,
} from '../utils/apiHealth';

const STATUS_STYLES = {
  [HEALTH_STATES.CONNECTED]: {
    badge: 'border-emerald-200 bg-emerald-50 text-emerald-700',
    Icon: Wifi,
  },
  [HEALTH_STATES.DISCONNECTED]: {
    badge: 'border-rose-200 bg-rose-50 text-rose-700',
    Icon: WifiOff,
  },
  [HEALTH_STATES.CHECKING]: {
    badge: 'border-blue-200 bg-blue-50 text-[#0041A8]',
    Icon: Loader2,
  },
};

function getFailureTag(failureKind) {
  if (failureKind === 'timeout') {
    return {
      text: 'Timeout',
      className: 'border-amber-200 bg-amber-50 text-amber-800',
      Icon: Clock,
    };
  }
  if (failureKind === 'degraded') {
    return {
      text: 'Model Degraded',
      className: 'border-amber-200 bg-amber-50 text-amber-800',
      Icon: AlertTriangle,
    };
  }
  if (failureKind === 'network') {
    return {
      text: 'Connection Failed',
      className: 'border-rose-200 bg-rose-50 text-rose-700',
      Icon: WifiOff,
    };
  }
  return null;
}

export default function ApiHealthStatus({ health, onRetry }) {
  const style = STATUS_STYLES[health?.status] || STATUS_STYLES[HEALTH_STATES.CHECKING];
  const StatusIcon = style.Icon;
  const isChecking = Boolean(health?.isChecking);
  const failureTag =
    !isChecking && health?.status === HEALTH_STATES.DISCONNECTED
      ? getFailureTag(health?.failureKind)
      : null;
  const lastOkLabel = formatHealthTimestamp(health?.lastSuccessfulCheckAt);
  const uptimeLabel = formatUptime(health?.uptimeSeconds);
  const pollSeconds =
    typeof health?.pollIntervalMs === 'number' && health.pollIntervalMs > 0
      ? Math.round(health.pollIntervalMs / 1000)
      : 0;

  return (
    <section
      aria-label="Backend API connectivity status"
      className="flex flex-wrap items-center justify-between gap-2.5 rounded-xl border border-[#E5E9F2] bg-white px-4 py-2.5 shadow-[0_1px_3px_rgba(15,23,42,0.04)]"
    >
      <div className="flex min-w-0 flex-wrap items-center gap-2" role="status" aria-live="polite">
        <span className="text-[12.5px] font-semibold text-slate-800">Backend API</span>
        <span
          className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold ${style.badge}`}
        >
          <StatusIcon
            className={`h-3.5 w-3.5 ${isChecking ? 'animate-spin' : ''}`}
            strokeWidth={2}
            aria-hidden="true"
          />
          {health?.label || 'Checking'}
        </span>

        {failureTag && (
          <span
            className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10.5px] font-semibold ${failureTag.className}`}
          >
            <failureTag.Icon className="h-3 w-3" strokeWidth={2} aria-hidden="true" />
            {failureTag.text}
          </span>
        )}

        {health?.detail && (
          <span
            className="min-w-0 max-w-full truncate text-[12px] text-slate-500"
            title={health.detail}
          >
            {health.detail}
          </span>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-2 text-[11px]">
        <span
          className="inline-flex items-center gap-1 rounded-md border border-slate-200 bg-slate-50 px-2 py-0.5 text-slate-600 tabular-nums"
          title={
            health?.lastSuccessfulCheckAt
              ? `Last successful live /health check: ${health.lastSuccessfulCheckAt}`
              : 'No successful live /health check recorded yet in this session.'
          }
        >
          <Clock className="h-3 w-3 text-slate-400" strokeWidth={2} aria-hidden="true" />
          Last OK: {lastOkLabel}
        </span>

        {!isChecking &&
          health?.status === HEALTH_STATES.CONNECTED &&
          ((health.latencyMs !== null && health.latencyMs !== undefined) || uptimeLabel) && (
            <span className="hidden items-center gap-1 rounded-md border border-emerald-100 bg-emerald-50/70 px-2 py-0.5 text-emerald-700 tabular-nums sm:inline-flex">
              {health.latencyMs !== null && health.latencyMs !== undefined
                ? `${health.latencyMs}ms`
                : null}
              {health.latencyMs !== null && health.latencyMs !== undefined && uptimeLabel
                ? ' · '
                : null}
              {uptimeLabel ? `up ${uptimeLabel}` : null}
            </span>
          )}

        {pollSeconds > 0 && (
          <span
            className="hidden text-[10.5px] text-slate-400 xl:inline"
            title="Automatically polls GET /health while this tab is visible."
          >
            Auto {pollSeconds}s
          </span>
        )}

        <span
          className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[10.5px] font-medium ${
            health?.isMockDataMode
              ? 'border-amber-200 bg-amber-50 text-amber-800'
              : 'border-blue-200 bg-blue-50 text-[#0041A8]'
          }`}
          title={
            health?.isMockDataMode
              ? 'Dashboard metrics and queues currently display synthetic demo data regardless of API connectivity.'
              : 'UI data calls are configured to use the live FastAPI backend.'
          }
        >
          <Database className="h-3 w-3" strokeWidth={2} aria-hidden="true" />
          {health?.isMockDataMode ? 'Mock Data Mode' : 'Live API Mode'}
        </span>

        <button
          type="button"
          onClick={onRetry}
          disabled={isChecking}
          className="inline-flex items-center gap-1.5 rounded-lg border border-[#E5E9F2] bg-white px-2.5 py-1 text-[12px] font-medium text-slate-700 transition-colors hover:border-[#0041A8]/30 hover:bg-blue-50/50 hover:text-[#0041A8] disabled:cursor-not-allowed disabled:opacity-60"
        >
          <RefreshCw
            className={`h-3.5 w-3.5 ${isChecking ? 'animate-spin' : ''}`}
            strokeWidth={2}
            aria-hidden="true"
          />
          Retry
        </button>
      </div>
    </section>
  );
}
