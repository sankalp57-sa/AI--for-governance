import React from 'react';
import { CheckCircle2, Inbox, RefreshCw, Smile } from 'lucide-react';
import { FEEDBACK_RATING, SLA_PERFORMANCE, STATUS_KPIS } from '../data/mockDashboardData';

const KPI_ICONS = {
  Inbox,
  RefreshCw,
  CheckCircle2,
};

function SlaRingGauge({ percentage, target }) {
  const radius = 44;
  const strokeWidth = 7;
  const circumference = 2 * Math.PI * radius;
  const clamped = Math.max(0, Math.min(100, percentage));
  const strokeDashoffset = circumference - (clamped / 100) * circumference;

  return (
    <div className="flex flex-col items-center justify-center">
      <div className="relative flex h-28 w-28 items-center justify-center">
        <svg className="h-28 w-28 -rotate-90" viewBox="0 0 104 104" aria-label={`Service Level ${percentage}%`}>
          <circle
            cx="52"
            cy="52"
            r={radius}
            fill="none"
            stroke="#E5E9F2"
            strokeWidth={strokeWidth}
          />
          <circle
            cx="52"
            cy="52"
            r={radius}
            fill="none"
            stroke="#10B981"
            strokeWidth={strokeWidth}
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={strokeDashoffset}
          />
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
          <span className="text-[11px] font-medium text-slate-600">Service Level</span>
          <span className="tabular-nums text-[20px] font-bold leading-tight text-slate-900">
            {percentage.toFixed(1)}%
          </span>
          <span className="text-[10.5px] text-slate-400">Target {target}%</span>
        </div>
      </div>
    </div>
  );
}

export default function KpiOverviewStrip() {
  return (
    <section
      aria-label="Operational KPI summary"
      className="rounded-2xl border border-[#E5E9F2] bg-white px-5 py-4 shadow-[0_1px_3px_rgba(15,23,42,0.04)]"
    >
      <div className="grid grid-cols-1 items-center gap-6 xl:grid-cols-12">
        {/* Left 3 status KPIs with bottom accent lines */}
        <div className="grid grid-cols-1 gap-5 sm:grid-cols-3 xl:col-span-7">
          {STATUS_KPIS.map((kpi) => {
            const Icon = KPI_ICONS[kpi.icon] || Inbox;
            const badgeClass =
              kpi.deltaTone === 'coral'
                ? 'bg-rose-500 text-white'
                : 'bg-emerald-500 text-white';

            return (
              <div key={kpi.id} className="flex flex-col justify-between">
                <div>
                  <div
                    className={`mb-2.5 inline-flex h-9 w-9 items-center justify-center rounded-lg border ${kpi.iconBg}`}
                  >
                    <Icon className="h-[18px] w-[18px]" strokeWidth={1.9} />
                  </div>
                  <p className="text-[13px] font-semibold text-slate-800">{kpi.label}</p>
                  <p className="text-[11px] text-slate-400">{kpi.subtitle}</p>
                  <div className="mt-2 flex items-center gap-2.5">
                    <span className="tabular-nums text-[28px] font-bold leading-none text-slate-900">
                      {kpi.value}
                    </span>
                    <span
                      className={`inline-flex items-center rounded-full px-2 py-0.5 text-[10.5px] font-semibold ${badgeClass}`}
                    >
                      {kpi.delta}
                    </span>
                  </div>
                </div>
                <div
                  className="mt-3.5 h-[2.5px] w-full rounded-full"
                  style={{ backgroundColor: kpi.accentColor }}
                />
              </div>
            );
          })}
        </div>

        {/* Right: Circular SLA indicator + Citizen Feedback Rating */}
        <div className="grid grid-cols-1 items-center gap-5 border-t border-slate-100 pt-4 sm:grid-cols-2 xl:col-span-5 xl:border-l xl:border-t-0 xl:pl-6 xl:pt-0">
          <div className="flex flex-col items-center">
            <SlaRingGauge
              percentage={SLA_PERFORMANCE.percentage}
              target={SLA_PERFORMANCE.target}
            />
            <span className="mt-1 text-[10.5px] text-slate-400">Demo SLA Target</span>
          </div>

          <div className="flex flex-col items-center text-center">
            <div className="mb-2 inline-flex h-10 w-10 items-center justify-center rounded-full border border-blue-200 bg-blue-50 text-[#0041A8]">
              <Smile className="h-5 w-5" strokeWidth={1.9} />
            </div>
            <p className="text-[13px] font-semibold text-slate-800">{FEEDBACK_RATING.label}</p>
            <p className="text-[11px] text-slate-400">{FEEDBACK_RATING.subtitle}</p>
            <p className="mt-2 flex items-baseline gap-1.5">
              <span className="tabular-nums text-[26px] font-bold leading-none text-slate-900">
                {FEEDBACK_RATING.score.toFixed(1)}
              </span>
              <span className="text-sm font-medium text-slate-500">of {FEEDBACK_RATING.max}</span>
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
