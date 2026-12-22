import React from 'react';
import { MoreVertical } from 'lucide-react';
import { DEPARTMENT_DISTRIBUTION } from '../data/mockDashboardData';

export default function DepartmentDistributionCard() {
  return (
    <section className="flex flex-col justify-between rounded-2xl border border-[#E5E9F2] bg-white p-5 shadow-[0_1px_3px_rgba(15,23,42,0.04)]">
      <div>
        <div className="mb-4 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <h2 className="text-[15px] font-semibold text-slate-900">
              Department-wise Distribution
            </h2>
          </div>
          <MoreVertical className="h-4 w-4 text-slate-400" aria-hidden="true" />
        </div>

        <div className="divide-y divide-slate-100">
          {DEPARTMENT_DISTRIBUTION.map((dept) => (
            <div
              key={dept.id}
              className="grid grid-cols-12 items-center gap-3 py-3 first:pt-1 last:pb-1"
            >
              <div className="col-span-6 sm:col-span-5">
                <p className="text-[13px] font-medium text-slate-800">{dept.name}</p>
                <p className="text-[11px] text-slate-400">{dept.count} demo cases</p>
              </div>
              <div className="col-span-6 sm:col-span-7">
                <div className="h-2.5 w-full overflow-hidden rounded-sm bg-slate-100">
                  <div
                    className="h-full rounded-sm transition-all"
                    style={{
                      width: `${Math.min(100, Math.max(8, dept.share * 3))}%`,
                      backgroundColor: dept.barColor,
                    }}
                  />
                </div>
                <p className="mt-1 tabular-nums text-[11.5px] font-medium text-slate-500">
                  {dept.share}%
                </p>
              </div>
            </div>
          ))}
        </div>
      </div>

      <p className="mt-3 border-t border-slate-100 pt-2.5 text-[11px] text-slate-400">
        Illustrative distribution across CivicAI&apos;s 5 departments and escalated review queue.
      </p>
    </section>
  );
}
