import React, { useMemo, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  Filter,
  RotateCcw,
  Search,
  ShieldAlert,
  ShieldCheck,
} from 'lucide-react';
import { COMPLAINTS_QUEUE } from '../data/mockDashboardData';
import ComplaintDetailPanel from './ComplaintDetailPanel';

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

const DEPARTMENTS = [
  'All',
  'Sanitation',
  'Water Supply',
  'Roads',
  'Street Lighting',
  'Drainage',
  'Needs Review',
];

const STATUSES = ['All', 'Open', 'Needs Review', 'In Progress', 'Resolved'];
const PRIORITIES = ['All', 'High', 'Medium', 'Low'];

export default function ComplaintsPage({ searchQuery, onSearchChange }) {
  const [departmentFilter, setDepartmentFilter] = useState('All');
  const [statusFilter, setStatusFilter] = useState('All');
  const [priorityFilter, setPriorityFilter] = useState('All');
  const [pageSize, setPageSize] = useState(5);
  const [currentPage, setCurrentPage] = useState(1);
  const [selectedId, setSelectedId] = useState(COMPLAINTS_QUEUE[1].id);

  const filtered = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return COMPLAINTS_QUEUE.filter((item) => {
      if (departmentFilter !== 'All' && item.department !== departmentFilter) return false;
      if (statusFilter !== 'All' && item.status !== statusFilter) return false;
      if (priorityFilter !== 'All' && item.priority !== priorityFilter) return false;
      if (!q) return true;
      return (
        item.id.toLowerCase().includes(q) ||
        item.summary.toLowerCase().includes(q) ||
        item.department.toLowerCase().includes(q) ||
        item.language.toLowerCase().includes(q)
      );
    });
  }, [searchQuery, departmentFilter, statusFilter, priorityFilter]);

  const totalPages = Math.max(1, Math.ceil(filtered.length / pageSize));
  const safePage = Math.min(currentPage, totalPages);
  const startIndex = (safePage - 1) * pageSize;
  const paginated = filtered.slice(startIndex, startIndex + pageSize);

  const selectedComplaint =
    filtered.find((item) => item.id === selectedId) || null;

  const hasActiveFilters =
    searchQuery.trim() !== '' ||
    departmentFilter !== 'All' ||
    statusFilter !== 'All' ||
    priorityFilter !== 'All';

  const handleResetFilters = () => {
    onSearchChange('');
    setDepartmentFilter('All');
    setStatusFilter('All');
    setPriorityFilter('All');
    setCurrentPage(1);
  };

  return (
    <div className="space-y-4">
      {/* Filter & Search Toolbar */}
      <section className="rounded-2xl border border-[#E5E9F2] bg-white p-4 shadow-[0_1px_3px_rgba(15,23,42,0.04)]">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <h2 className="text-[15px] font-semibold text-slate-900">
              Complaints Triage Queue
            </h2>
            <span className="rounded-full border border-blue-200 bg-blue-50 px-2 py-0.5 text-[10.5px] font-medium text-[#0041A8]">
              Synthetic Demo Data
            </span>
          </div>
          <span className="text-xs text-slate-500">
            {filtered.length} of {COMPLAINTS_QUEUE.length} complaints shown
          </span>
        </div>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-12">
          {/* Search by complaint ID or text */}
          <div className="relative md:col-span-5">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
            <input
              type="search"
              value={searchQuery}
              onChange={(e) => {
                onSearchChange(e.target.value);
                setCurrentPage(1);
              }}
              placeholder="Search by ID (e.g. SYN-019) or complaint text..."
              aria-label="Search complaints by ID or text"
              className="h-9 w-full rounded-lg border border-[#E5E9F2] bg-[#F8FAFC] pl-9 pr-3 text-[13px] text-slate-800 placeholder:text-slate-400 focus:border-[#0041A8] focus:bg-white focus:outline-none"
            />
          </div>

          {/* Department filter */}
          <div className="md:col-span-2">
            <select
              value={departmentFilter}
              onChange={(e) => {
                setDepartmentFilter(e.target.value);
                setCurrentPage(1);
              }}
              aria-label="Filter by department"
              className="h-9 w-full rounded-lg border border-[#E5E9F2] bg-white px-2.5 text-xs font-medium text-slate-700 focus:border-[#0041A8] focus:outline-none"
            >
              {DEPARTMENTS.map((dept) => (
                <option key={dept} value={dept}>
                  {dept === 'All' ? 'Department: All' : dept}
                </option>
              ))}
            </select>
          </div>

          {/* Status filter */}
          <div className="md:col-span-2">
            <select
              value={statusFilter}
              onChange={(e) => {
                setStatusFilter(e.target.value);
                setCurrentPage(1);
              }}
              aria-label="Filter by status"
              className="h-9 w-full rounded-lg border border-[#E5E9F2] bg-white px-2.5 text-xs font-medium text-slate-700 focus:border-[#0041A8] focus:outline-none"
            >
              {STATUSES.map((st) => (
                <option key={st} value={st}>
                  {st === 'All' ? 'Status: All' : st}
                </option>
              ))}
            </select>
          </div>

          {/* Priority filter */}
          <div className="md:col-span-2">
            <select
              value={priorityFilter}
              onChange={(e) => {
                setPriorityFilter(e.target.value);
                setCurrentPage(1);
              }}
              aria-label="Filter by priority"
              className="h-9 w-full rounded-lg border border-[#E5E9F2] bg-white px-2.5 text-xs font-medium text-slate-700 focus:border-[#0041A8] focus:outline-none"
            >
              {PRIORITIES.map((p) => (
                <option key={p} value={p}>
                  {p === 'All' ? 'Priority: All' : p}
                </option>
              ))}
            </select>
          </div>

          {/* Reset button */}
          <div className="flex items-center md:col-span-1 md:justify-end">
            <button
              type="button"
              onClick={handleResetFilters}
              disabled={!hasActiveFilters}
              className="inline-flex h-9 w-full items-center justify-center gap-1 rounded-lg border border-[#E5E9F2] bg-white px-2.5 text-xs font-medium text-slate-600 transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-40"
              title="Reset search and filters"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              <span className="md:hidden">Reset</span>
            </button>
          </div>
        </div>
      </section>

      {/* Main Content: Table + Side Detail Panel */}
      <div className="grid grid-cols-1 items-start gap-5 xl:grid-cols-12">
        <section
          className={`rounded-2xl border border-[#E5E9F2] bg-white p-5 shadow-[0_1px_3px_rgba(15,23,42,0.04)] ${
            selectedComplaint ? 'xl:col-span-7' : 'xl:col-span-12'
          }`}
        >
          <div className="mb-3 flex items-center justify-between text-xs text-slate-500">
            <span className="inline-flex items-center gap-1.5">
              <Filter className="h-3.5 w-3.5 text-[#0041A8]" />
              Click any complaint row to inspect ML &amp; rule evidence
            </span>
            <div className="flex items-center gap-2">
              <label htmlFor="complaints-page-size" className="text-slate-400">
                Rows:
              </label>
              <select
                id="complaints-page-size"
                value={pageSize}
                onChange={(e) => {
                  setPageSize(Number(e.target.value));
                  setCurrentPage(1);
                }}
                className="h-7 rounded-md border border-[#E5E9F2] bg-white px-2 text-xs font-medium text-slate-700 focus:border-[#0041A8] focus:outline-none"
              >
                <option value={5}>5</option>
                <option value={10}>10</option>
                <option value={15}>15</option>
              </select>
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full min-w-[680px] border-collapse text-left">
              <thead>
                <tr className="border-b border-slate-100 text-[11.5px] font-medium text-slate-400">
                  <th className="py-2.5 pr-3 font-medium">ID</th>
                  <th className="py-2.5 pr-3 font-medium">Date</th>
                  <th className="py-2.5 pr-3 font-medium">Complaint Description</th>
                  <th className="py-2.5 pr-3 font-medium">Department</th>
                  <th className="py-2.5 pr-3 font-medium">Priority</th>
                  <th className="py-2.5 pr-3 font-medium">Language</th>
                  <th className="py-2.5 pr-3 font-medium">Review</th>
                  <th className="py-2.5 text-right font-medium">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-[12.5px]">
                {paginated.length === 0 ? (
                  <tr>
                    <td colSpan={8} className="py-8 text-center text-xs text-slate-400">
                      No synthetic complaints match your search or filters.
                    </td>
                  </tr>
                ) : (
                  paginated.map((item) => {
                    const isSelected = selectedComplaint && selectedComplaint.id === item.id;
                    const statusStyle =
                      STATUS_BADGE[item.status] || 'border-slate-300 bg-slate-50 text-slate-700';
                    const priorityStyle =
                      PRIORITY_BADGE[item.priority] || 'bg-slate-100 text-slate-600 border-slate-200';

                    return (
                      <tr
                        key={item.id}
                        onClick={() => setSelectedId(item.id)}
                        className={`cursor-pointer transition-colors ${
                          isSelected ? 'bg-blue-50/60' : 'hover:bg-slate-50'
                        }`}
                      >
                        <td className="whitespace-nowrap py-3 pr-3 font-semibold text-[#0041A8]">
                          {item.id}
                        </td>
                        <td className="whitespace-nowrap py-3 pr-3 text-[11.5px] text-slate-500">
                          {item.date}
                        </td>
                        <td className="max-w-[230px] truncate py-3 pr-3 text-slate-700" title={item.summary}>
                          {item.summary}
                        </td>
                        <td className="whitespace-nowrap py-3 pr-3 font-medium text-slate-700">
                          {item.department}
                        </td>
                        <td className="whitespace-nowrap py-3 pr-3">
                          <span
                            className={`inline-flex items-center rounded border px-1.5 py-0.5 text-[10.5px] font-medium ${priorityStyle}`}
                          >
                            {item.priority}
                          </span>
                        </td>
                        <td className="whitespace-nowrap py-3 pr-3 text-slate-500">
                          {item.language}
                        </td>
                        <td className="whitespace-nowrap py-3 pr-3">
                          {item.reviewRequired ? (
                            <span
                              className="inline-flex items-center gap-1 text-[11px] font-medium text-rose-600"
                              title="Human review required"
                            >
                              <ShieldAlert className="h-3.5 w-3.5" />
                              Review
                            </span>
                          ) : (
                            <span
                              className="inline-flex items-center gap-1 text-[11px] font-medium text-emerald-600"
                              title="Reviewed"
                            >
                              <ShieldCheck className="h-3.5 w-3.5" />
                              Confirmed
                            </span>
                          )}
                        </td>
                        <td className="whitespace-nowrap py-3 text-right">
                          <span
                            className={`inline-flex min-w-[84px] items-center justify-center rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${statusStyle}`}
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

          {/* Pagination Footer */}
          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-3 text-xs text-slate-500">
            <span>
              {filtered.length === 0
                ? 'Showing 0 results'
                : `Showing ${startIndex + 1}–${Math.min(startIndex + pageSize, filtered.length)} of ${filtered.length} synthetic complaints`}
            </span>

            <div className="flex items-center gap-1.5">
              <button
                type="button"
                onClick={() => setCurrentPage((p) => Math.max(1, p - 1))}
                disabled={safePage <= 1}
                className="inline-flex h-7 items-center gap-1 rounded-md border border-[#E5E9F2] bg-white px-2 text-xs font-medium text-slate-600 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
                Prev
              </button>

              {Array.from({ length: totalPages }, (_, idx) => idx + 1).map((pageNum) => (
                <button
                  key={pageNum}
                  type="button"
                  onClick={() => setCurrentPage(pageNum)}
                  className={`inline-flex h-7 w-7 items-center justify-center rounded-md text-xs font-semibold transition-colors ${
                    pageNum === safePage
                      ? 'bg-[#0041A8] text-white'
                      : 'border border-[#E5E9F2] bg-white text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  {pageNum}
                </button>
              ))}

              <button
                type="button"
                onClick={() => setCurrentPage((p) => Math.min(totalPages, p + 1))}
                disabled={safePage >= totalPages}
                className="inline-flex h-7 items-center gap-1 rounded-md border border-[#E5E9F2] bg-white px-2 text-xs font-medium text-slate-600 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-40"
              >
                Next
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </section>

        {/* Detailed Side Panel */}
        {selectedComplaint && (
          <div className="xl:col-span-5">
            <ComplaintDetailPanel
              complaint={selectedComplaint}
              onClose={() => setSelectedId(null)}
            />
          </div>
        )}
      </div>

      <footer className="flex flex-wrap items-center justify-between gap-2 pt-1 text-[11px] text-slate-400">
        <span>
          CivicAI v0.9-dev · Complaints Queue (Synthetic demo dataset only · No live backend connected)
        </span>
        <span>
          ML scores are uncalibrated; human confirmation is required for every final route.
        </span>
      </footer>
    </div>
  );
}
