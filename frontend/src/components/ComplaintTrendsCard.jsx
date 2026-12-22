import React, { useState } from 'react';
import { CalendarDays } from 'lucide-react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { COMPLAINT_TRENDS_14D, COMPLAINT_TRENDS_7D } from '../data/mockDashboardData';

function CustomTrendTooltip({ active, payload, label }) {
  if (!active || !payload || !payload.length) return null;

  return (
    <div className="rounded-xl border border-[#E5E9F2] bg-white px-3.5 py-2.5 shadow-md">
      <p className="mb-1.5 text-[11px] font-semibold text-slate-500">{label} · Demo</p>
      <div className="space-y-1">
        {payload.map((entry) => (
          <div key={entry.dataKey} className="flex items-center justify-between gap-5 text-xs">
            <span className="flex items-center gap-2 text-slate-600">
              <span
                className="inline-block h-[2.5px] w-3 rounded-full"
                style={{ backgroundColor: entry.color }}
              />
              {entry.name}
            </span>
            <span className="tabular-nums font-bold text-slate-900">{entry.value}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

export default function ComplaintTrendsCard() {
  const [range, setRange] = useState('14d');
  const data = range === '7d' ? COMPLAINT_TRENDS_7D : COMPLAINT_TRENDS_14D;

  return (
    <section className="rounded-2xl border border-[#E5E9F2] bg-white p-5 shadow-[0_1px_3px_rgba(15,23,42,0.04)]">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <h2 className="text-[15px] font-semibold text-slate-900">Total Complaints</h2>
          <span className="rounded bg-slate-100 px-2 py-0.5 text-[10.5px] font-medium text-slate-500">
            Demo Trend
          </span>
        </div>

        <div className="flex items-center gap-4">
          <div className="hidden items-center gap-4 text-xs text-slate-600 sm:flex">
            <span className="flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-[#0041A8]" />
              Pending
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-2 w-2 rounded-full bg-[#38BDF8]" />
              In Progress
            </span>
          </div>

          <div className="relative flex items-center">
            <CalendarDays className="pointer-events-none absolute left-2.5 h-3.5 w-3.5 text-slate-400" />
            <select
              value={range}
              onChange={(e) => setRange(e.target.value)}
              aria-label="Complaint trend date range"
              className="h-8 rounded-lg border border-[#E5E9F2] bg-white pl-8 pr-3 text-xs font-medium text-slate-700 focus:border-[#0041A8] focus:outline-none"
            >
              <option value="14d">Dec 08 – Dec 21</option>
              <option value="7d">Last 7 Days</option>
            </select>
          </div>
        </div>
      </div>

      <div className="h-[220px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 8, right: 12, left: -18, bottom: 0 }}>
            <CartesianGrid stroke="#EEF2F6" vertical={false} />
            <XAxis
              dataKey="date"
              tick={{ fill: '#64748B', fontSize: 11 }}
              axisLine={false}
              tickLine={false}
              dy={6}
            />
            <YAxis
              tick={{ fill: '#64748B', fontSize: 11 }}
              axisLine={false}
              tickLine={false}
              domain={[0, 50]}
              ticks={[0, 10, 20, 30, 40, 50]}
            />
            <Tooltip content={<CustomTrendTooltip />} />
            <Line
              type="monotone"
              dataKey="pending"
              name="Pending"
              stroke="#0041A8"
              strokeWidth={2}
              dot={false}
              activeDot={{ r: 5, fill: '#0041A8', stroke: '#DBEAFE', strokeWidth: 4 }}
            />
            <Line
              type="monotone"
              dataKey="inProgress"
              name="In Progress"
              stroke="#38BDF8"
              strokeWidth={2}
              dot={false}
              activeDot={{ r: 5, fill: '#38BDF8', stroke: '#E0F2FE', strokeWidth: 4 }}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </section>
  );
}
