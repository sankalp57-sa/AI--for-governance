import React from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  FileText,
  Scale,
  ShieldAlert,
  Sparkles,
  X,
} from 'lucide-react';

const STATUS_BADGE = {
  Open: 'border-[#38BDF8] bg-sky-50/70 text-[#0284C7]',
  Resolved: 'border-emerald-600 bg-emerald-500 text-white',
  'In Progress': 'border-amber-300 bg-amber-50 text-amber-600',
  'Needs Review': 'border-rose-300 bg-rose-50 text-rose-600',
};

const PRIORITY_BADGE = {
  High: 'bg-rose-50 text-rose-700 border-rose-200',
  Medium: 'bg-amber-50 text-amber-700 border-amber-200',
  Low: 'bg-slate-100 text-slate-600 border-slate-200',
};

export default function ComplaintDetailPanel({ complaint, onClose }) {
  if (!complaint) return null;

  const statusStyle =
    STATUS_BADGE[complaint.status] || 'border-slate-300 bg-slate-50 text-slate-700';
  const priorityStyle =
    PRIORITY_BADGE[complaint.priority] || 'bg-slate-100 text-slate-600 border-slate-200';

  return (
    <aside
      aria-label="Complaint routing inspection panel"
      className="flex flex-col rounded-2xl border border-[#E5E9F2] bg-white shadow-[0_2px_10px_rgba(15,23,42,0.06)]"
    >
      {/* Header */}
      <div className="flex items-start justify-between border-b border-slate-100 px-5 py-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[15px] font-bold text-slate-900">{complaint.id}</span>
            <span
              className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${statusStyle}`}
            >
              {complaint.status}
            </span>
            <span
              className={`inline-flex items-center rounded-md border px-2 py-0.5 text-[11px] font-medium ${priorityStyle}`}
            >
              {complaint.priority} Priority
            </span>
          </div>
          <p className="mt-1 text-[11.5px] text-slate-400">
            {complaint.date} · {complaint.channel} · {complaint.language} · Synthetic Demo
          </p>
        </div>

        <button
          type="button"
          onClick={onClose}
          className="rounded-lg p-1.5 text-slate-400 transition-colors hover:bg-slate-100 hover:text-slate-700"
          aria-label="Close complaint detail panel"
        >
          <X className="h-4 w-4" />
        </button>
      </div>

      <div className="space-y-4 p-5 text-[12.5px]">
        {/* Human Review Indicator */}
        {complaint.reviewRequired ? (
          <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50/70 p-3">
            <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
            <div>
              <p className="text-xs font-semibold text-rose-800">
                Human Review Required
              </p>
              <p className="mt-0.5 text-[11.5px] text-rose-700/90">
                Do not auto-close or dispatch without human staff confirmation.
              </p>
            </div>
          </div>
        ) : (
          <div className="flex items-start gap-2.5 rounded-xl border border-emerald-200 bg-emerald-50/70 p-3">
            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
            <div>
              <p className="text-xs font-semibold text-emerald-800">
                Reviewed / Staff Confirmed (Demo)
              </p>
              <p className="mt-0.5 text-[11.5px] text-emerald-700/90">
                Staff confirmation remains mandatory for all final department routes.
              </p>
            </div>
          </div>
        )}

        {/* Original Complaint */}
        <div>
          <div className="mb-1.5 flex items-center gap-1.5 text-[11.5px] font-semibold uppercase tracking-wide text-slate-500">
            <FileText className="h-3.5 w-3.5 text-[#0041A8]" />
            Original Complaint
          </div>
          <div className="rounded-xl border border-slate-200/80 bg-[#F8FAFC] p-3 text-[13px] leading-relaxed text-slate-800">
            “{complaint.summary}”
          </div>
        </div>

        {/* Predicted Department + Uncalibrated ML Score */}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div className="rounded-xl border border-[#E5E9F2] p-3">
            <p className="text-[11px] font-medium text-slate-400">Predicted Department</p>
            <p className="mt-1 text-sm font-bold text-slate-900">{complaint.department}</p>
            <p className="mt-0.5 text-[11px] font-medium text-[#0041A8]">
              {complaint.routingMethod}
            </p>
          </div>
          <div className="rounded-xl border border-[#E5E9F2] p-3">
            <p className="text-[11px] font-medium text-slate-400">
              ML Score (Uncalibrated · Not Confidence)
            </p>
            <p className="mt-1 tabular-nums text-sm font-bold text-slate-900">
              {complaint.mlScoreUncalibrated}
            </p>
            <p className="mt-0.5 text-[11px] text-slate-500">
              Top-two margin: <span className="tabular-nums font-medium">{complaint.scoreMargin}</span>
            </p>
          </div>
        </div>

        {/* Rule Evidence */}
        <div>
          <div className="mb-1.5 flex items-center gap-1.5 text-[11.5px] font-semibold uppercase tracking-wide text-slate-500">
            <Scale className="h-3.5 w-3.5 text-[#0041A8]" />
            Rule Evidence
          </div>
          <div className="rounded-xl border border-[#E5E9F2] bg-white px-3.5 py-2.5 text-slate-700">
            {complaint.ruleEvidence}
          </div>
        </div>

        {/* Alternative Departments */}
        <div>
          <div className="mb-2 flex items-center justify-between">
            <div className="flex items-center gap-1.5 text-[11.5px] font-semibold uppercase tracking-wide text-slate-500">
              <Sparkles className="h-3.5 w-3.5 text-[#0041A8]" />
              Alternative Departments
            </div>
            <span className="text-[10.5px] text-slate-400">Uncalibrated scores</span>
          </div>
          <div className="space-y-2 rounded-xl border border-[#E5E9F2] p-3">
            {(complaint.alternatives || []).map((alt) => {
              const pct = Math.min(100, Math.round(parseFloat(alt.score) * 100));
              return (
                <div key={alt.department} className="space-y-1">
                  <div className="flex items-center justify-between text-xs">
                    <span className="font-medium text-slate-700">{alt.department}</span>
                    <span className="tabular-nums font-semibold text-slate-800">{alt.score}</span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
                    <div
                      className="h-full rounded-full bg-[#0041A8]"
                      style={{ width: `${Math.max(12, pct * 2.5)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Review Reasons */}
        <div>
          <div className="mb-1.5 flex items-center gap-1.5 text-[11.5px] font-semibold uppercase tracking-wide text-slate-500">
            <AlertTriangle className="h-3.5 w-3.5 text-amber-500" />
            Review Reasons
          </div>
          <ul className="space-y-1.5 rounded-xl border border-[#E5E9F2] bg-[#F8FAFC] p-3 text-[12px] text-slate-700">
            {(complaint.reviewReasons || [complaint.reviewReason]).map((reason, idx) => (
              <li key={idx} className="flex items-start gap-2">
                <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[#0041A8]" />
                <span>{reason}</span>
              </li>
            ))}
          </ul>
        </div>

        <p className="border-t border-slate-100 pt-2.5 text-[11px] text-slate-400">
          Synthetic demo record only. No live municipal API or automated dispatch is connected.
        </p>
      </div>
    </aside>
  );
}
