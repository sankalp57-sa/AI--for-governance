import React, { useMemo, useState } from 'react';
import { MoreVertical, ShieldCheck } from 'lucide-react';
import { RECENT_COMPLAINTS } from '../data/mockDashboardData';

const STATUS_BADGE = {
  Open: 'border-[#38BDF8] bg-sky-50/70 text-[#0284C7]',
  Resolved: 'border-emerald-600 bg-emerald-500 text-white',
  'In Progress': 'border-amber-300 bg-amber-50 text-amber-600',
  'Needs Review': 'border-rose-300 bg-rose-50 text-rose-600',
};

export default function RecentComplaintsCard({ searchQuery }) {
  const [selectedId, setSelectedId] = useState(RECENT_COMPLAINTS[1].id);
  const [statusFilter, setStatusFilter] = useState('All');

  const filtered = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return RECENT_COMPLAINTS.filter((item) => {
      const matchesStatus = statusFilter === 'All' || item.status === statusFilter;
      if (!matchesStatus) return false;
      if (!q) return true;
      return (
        item.id.toLowerCase().includes(q) ||
        item.department.toLowerCase().includes(q) ||
        item.language.toLowerCase().includes(q) ||
        item.summary.toLowerCase().includes(q) ||
        item.status.toLowerCase().includes(q)
      );
    });
  }, [searchQuery, statusFilter]);

  const selected =
    filtered.find((c) => c.id === selectedId) || filtered[0] || null;

  return (
    <section className="flex flex-col rounded-2xl border border-[#E5E9F2] bg-white p-5 shadow-[0_1px_3px_rgba(15,23,42,0.04)]">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <h2 className="text-[15px] font-semibold text-slate-900">Recent Complaints</h2>
          <span className="rounded bg-slate-100 px-2 py-0.5 text-[10.5px] font-medium text-slate-500">
            Synthetic Demo
          </span>
        </div>
        <div className="flex items-center gap-2">
          <select
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            aria-label="Filter recent complaints by status"
            className="h-7 rounded-md border border-[#E5E9F2] bg-white px-2 text-xs text-slate-600 focus:border-[#0041A8] focus:outline-none"
          >
            <option value="All">All statuses</option>
            <option value="Open">Open</option>
            <option value="Needs Review">Needs Review</option>
            <option value="In Progress">In Progress</option>
            <option value="Resolved">Resolved</option>
          </select>
          <MoreVertical className="h-4 w-4 text-slate-400" aria-hidden="true" />
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full min-w-[480px] border-collapse text-left">
          <thead>
            <tr className="border-b border-slate-100 text-[11.5px] font-medium text-slate-400">
              <th className="py-2 pr-3 font-medium">Date</th>
              <th className="py-2 pr-3 font-medium">ID</th>
              <th className="py-2 pr-3 font-medium">Department</th>
              <th className="py-2 pr-3 font-medium">Language</th>
              <th className="py-2 text-right font-medium">Status</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100 text-[12.5px]">
            {filtered.length === 0 ? (
              <tr>
                <td colSpan={5} className="py-6 text-center text-xs text-slate-400">
                  No demo complaints match the current filter.
                </td>
              </tr>
            ) : (
              filtered.map((item) => {
                const isSelected = selected && selected.id === item.id;
                const badgeStyle =
                  STATUS_BADGE[item.status] || 'border-slate-300 bg-slate-50 text-slate-700';

                return (
                  <tr
                    key={item.id}
                    onClick={() => setSelectedId(item.id)}
                    className={`cursor-pointer transition-colors ${
                      isSelected ? 'bg-blue-50/50' : 'hover:bg-slate-50'
                    }`}
                  >
                    <td className="whitespace-nowrap py-2.5 pr-3 text-slate-500">{item.date}</td>
                    <td className="whitespace-nowrap py-2.5 pr-3 font-semibold text-slate-800">
                      {item.id}
                    </td>
                    <td className="py-2.5 pr-3 text-slate-700">{item.department}</td>
                    <td className="py-2.5 pr-3 text-slate-500">{item.language}</td>
                    <td className="py-2.5 text-right">
                      <span
                        className={`inline-flex min-w-[84px] items-center justify-center rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${badgeStyle}`}
                      >
                        {item.status}
                      </span>
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>

      {/* Compact CivicAI explainability preview strip for the selected demo complaint */}
      {selected && (
        <div className="mt-3 rounded-xl border border-slate-200/80 bg-[#F8FAFC] p-3 text-xs">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="font-semibold text-slate-800">
              {selected.id} · {selected.routingMethod}
            </span>
            <span className="inline-flex items-center gap-1 text-[11px] font-medium text-[#0041A8]">
              <ShieldCheck className="h-3.5 w-3.5" />
              ML score {selected.mlScoreUncalibrated} (uncalibrated)
            </span>
          </div>
          <p className="mt-1 text-slate-600">“{selected.summary}”</p>
          <p className="mt-1 text-[11px] text-slate-500">
            <span className="font-medium text-slate-700">Rule evidence:</span> {selected.ruleEvidence} ·{' '}
            <span className="font-medium text-slate-700">Triage:</span> {selected.reviewReason}
          </p>
        </div>
      )}
    </section>
  );
}
