import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ClipboardCheck,
  FileText,
  Filter,
  RotateCcw,
  Scale,
  Search,
  ShieldAlert,
  Sparkles,
  UserCheck,
} from 'lucide-react';
import { COMPLAINTS_QUEUE } from '../data/mockDashboardData';
import {
  ACTION_CONFIRMED,
  ACTION_RETURNED,
  SELECTABLE_DEPARTMENTS,
  getInitialFinalDepartment,
  validateReviewSubmission,
} from '../utils/reviewValidation';

const REASON_FILTER_OPTIONS = [
  'All',
  'Below Threshold',
  'Close Top-Two Scores',
  'Rule / ML Conflict',
  'Multiple Rules Matched',
  'No Rule Match',
  'Vague / Needs Review',
];

const PRIORITY_BADGE = {
  High: 'bg-rose-50 text-rose-700 border-rose-200',
  Medium: 'bg-amber-50 text-amber-700 border-amber-200',
  Low: 'bg-slate-100 text-slate-600 border-slate-200',
};

const SESSION_STATE_BADGE = {
  'Pending Review': 'border-rose-300 bg-rose-50 text-rose-700',
  'Confirmed (Demo)': 'border-emerald-300 bg-emerald-50 text-emerald-700',
  'Returned for Review': 'border-amber-300 bg-amber-50 text-amber-700',
};

function getReviewReasonTags(item) {
  const joined = (item.reviewReasons || []).join(' ').toLowerCase();
  const tags = [];
  if (joined.includes('below review threshold')) tags.push('Below Threshold');
  if (joined.includes('margin threshold')) tags.push('Close Top-Two Scores');
  if (item.routingMethod === 'Rule / ML Conflict' || joined.includes('disagrees') || joined.includes('while ml top class')) {
    tags.push('Rule / ML Conflict');
  }
  if (item.routingMethod === 'Ambiguous Multi-Rule' || joined.includes('multiple rule categories')) {
    tags.push('Multiple Rules Matched');
  }
  if (joined.includes('no configured rule') || joined.includes('no configured department rule')) {
    tags.push('No Rule Match');
  }
  if (joined.includes('vague') || joined.includes('needs_review')) {
    tags.push('Vague / Needs Review');
  }
  return tags.length > 0 ? tags : ['Below Threshold'];
}

export default function HumanReviewPage({ searchQuery, onSearchChange }) {
  const reviewQueue = useMemo(
    () =>
      COMPLAINTS_QUEUE.filter((item) => item.reviewRequired).map((item) => ({
        ...item,
        reasonTags: getReviewReasonTags(item),
        mlPredictedDepartment:
          (item.alternatives && item.alternatives[0] && item.alternatives[0].department) ||
          item.department,
      })),
    []
  );

  const [reasonFilter, setReasonFilter] = useState('All');
  const [departmentFilter, setDepartmentFilter] = useState('All');
  const [priorityFilter, setPriorityFilter] = useState('All');
  const [selectedId, setSelectedId] = useState(reviewQueue[0]?.id || null);

  // In-memory React state for reviewer decisions (demo only; never persisted).
  const [decisionsById, setDecisionsById] = useState({});
  const [finalDepartment, setFinalDepartment] = useState(() =>
    getInitialFinalDepartment(reviewQueue[0])
  );
  const [reviewerId, setReviewerId] = useState('demo-reviewer-1');
  const [reviewNote, setReviewNote] = useState('');
  const [formErrors, setFormErrors] = useState({});

  const filteredQueue = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return reviewQueue.filter((item) => {
      if (reasonFilter !== 'All' && !item.reasonTags.includes(reasonFilter)) return false;
      if (
        departmentFilter !== 'All' &&
        item.department !== departmentFilter &&
        item.mlPredictedDepartment !== departmentFilter
      ) {
        return false;
      }
      if (priorityFilter !== 'All' && item.priority !== priorityFilter) return false;
      if (!q) return true;
      return (
        item.id.toLowerCase().includes(q) ||
        item.summary.toLowerCase().includes(q) ||
        item.department.toLowerCase().includes(q) ||
        item.mlPredictedDepartment.toLowerCase().includes(q)
      );
    });
  }, [reviewQueue, searchQuery, reasonFilter, departmentFilter, priorityFilter]);

  const selectedComplaint =
    filteredQueue.find((item) => item.id === selectedId) || filteredQueue[0] || null;

  useEffect(() => {
    if (!selectedComplaint) {
      setFinalDepartment('');
      setReviewNote('');
      setFormErrors({});
      return;
    }
    const existing = decisionsById[selectedComplaint.id] || null;
    setSelectedId(selectedComplaint.id);
    setFinalDepartment(getInitialFinalDepartment(selectedComplaint, existing));
    setReviewNote(existing ? existing.reviewNote : '');
    if (existing?.reviewerId) {
      setReviewerId(existing.reviewerId);
    }
    setFormErrors({});
  }, [selectedComplaint?.id]);

  const handleSelectComplaint = (item) => {
    setSelectedId(item.id);
    const existing = decisionsById[item.id];
    setFinalDepartment(getInitialFinalDepartment(item, existing));
    setReviewNote(existing ? existing.reviewNote : '');
    if (existing?.reviewerId) {
      setReviewerId(existing.reviewerId);
    }
    setFormErrors({});
  };

  const handleDecision = (actionStatus) => {
    if (!selectedComplaint) return;
    const existing = decisionsById[selectedComplaint.id] || null;
    const check = validateReviewSubmission({
      complaintId: selectedComplaint.id,
      actionStatus,
      finalDepartment,
      mlPredictedDepartment: selectedComplaint.mlPredictedDepartment,
      reviewerId,
      reviewNote,
      existingDecision: existing,
    });

    if (!check.valid) {
      setFormErrors(check.errors);
      return;
    }

    setFormErrors({});
    const record = {
      complaintId: selectedComplaint.id,
      status: actionStatus,
      mlPredictedDepartment: selectedComplaint.mlPredictedDepartment,
      finalDepartment: check.effectiveDepartment,
      reviewerId: check.cleanReviewer,
      reviewNote: check.cleanNote,
      timestamp: new Date().toLocaleTimeString([], {
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
      }),
      overrodeMl: check.overrodeMl,
    };
    setDecisionsById((prev) => ({
      ...prev,
      [selectedComplaint.id]: record,
    }));
  };

  const handleResetFilters = () => {
    onSearchChange('');
    setReasonFilter('All');
    setDepartmentFilter('All');
    setPriorityFilter('All');
  };

  const hasActiveFilters =
    searchQuery.trim() !== '' ||
    reasonFilter !== 'All' ||
    departmentFilter !== 'All' ||
    priorityFilter !== 'All';

  const confirmedCount = Object.values(decisionsById).filter(
    (d) => d.status === 'Confirmed (Demo)'
  ).length;
  const returnedCount = Object.values(decisionsById).filter(
    (d) => d.status === 'Returned for Review'
  ).length;
  const pendingCount = reviewQueue.length - confirmedCount - returnedCount;

  const activeDecision = selectedComplaint ? decisionsById[selectedComplaint.id] : null;

  return (
    <div className="space-y-4">
      {/* Demo Notice & Session Queue Summary Strip */}
      <section className="rounded-2xl border border-[#E5E9F2] bg-white p-4 shadow-[0_1px_3px_rgba(15,23,42,0.04)]">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-start gap-2.5">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-blue-200 bg-blue-50 text-[#0041A8]">
              <UserCheck className="h-[18px] w-[18px]" strokeWidth={1.9} />
            </div>
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-[15px] font-semibold text-slate-900">
                  Human-in-the-Loop Review Center
                </h2>
                <span className="rounded-full border border-blue-200 bg-blue-50 px-2 py-0.5 text-[10.5px] font-medium text-[#0041A8]">
                  Synthetic Demo · In-Memory Only
                </span>
              </div>
              <p className="mt-0.5 text-xs text-slate-500">
                Inspect flagged complaints, verify AI &amp; rule evidence, and record demo triage decisions. Decisions exist in browser memory only and are not persistently saved.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-1 font-semibold text-rose-700 tabular-nums">
              Pending: {pendingCount}
            </span>
            <span className="rounded-lg border border-emerald-200 bg-emerald-50 px-2.5 py-1 font-semibold text-emerald-700 tabular-nums">
              Confirmed: {confirmedCount}
            </span>
            <span className="rounded-lg border border-amber-200 bg-amber-50 px-2.5 py-1 font-semibold text-amber-700 tabular-nums">
              Returned: {returnedCount}
            </span>
          </div>
        </div>

        {/* Filter Bar: Search, Review Reason, Department, Priority */}
        <div className="mt-4 grid grid-cols-1 gap-3 border-t border-slate-100 pt-3.5 md:grid-cols-12">
          <div className="relative md:col-span-4">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
            <input
              type="search"
              value={searchQuery}
              onChange={(e) => onSearchChange(e.target.value)}
              placeholder="Search review queue by ID or text..."
              aria-label="Search review queue"
              className="h-9 w-full rounded-lg border border-[#E5E9F2] bg-[#F8FAFC] pl-9 pr-3 text-[13px] text-slate-800 placeholder:text-slate-400 focus:border-[#0041A8] focus:bg-white focus:outline-none"
            />
          </div>

          <div className="md:col-span-3">
            <select
              value={reasonFilter}
              onChange={(e) => setReasonFilter(e.target.value)}
              aria-label="Filter by review reason"
              className="h-9 w-full rounded-lg border border-[#E5E9F2] bg-white px-2.5 text-xs font-medium text-slate-700 focus:border-[#0041A8] focus:outline-none"
            >
              {REASON_FILTER_OPTIONS.map((opt) => (
                <option key={opt} value={opt}>
                  {opt === 'All' ? 'Review Reason: All' : opt}
                </option>
              ))}
            </select>
          </div>

          <div className="md:col-span-2">
            <select
              value={departmentFilter}
              onChange={(e) => setDepartmentFilter(e.target.value)}
              aria-label="Filter by department"
              className="h-9 w-full rounded-lg border border-[#E5E9F2] bg-white px-2.5 text-xs font-medium text-slate-700 focus:border-[#0041A8] focus:outline-none"
            >
              <option value="All">Department: All</option>
              {[...SELECTABLE_DEPARTMENTS, 'Needs Review'].map((dept) => (
                <option key={dept} value={dept}>
                  {dept}
                </option>
              ))}
            </select>
          </div>

          <div className="md:col-span-2">
            <select
              value={priorityFilter}
              onChange={(e) => setPriorityFilter(e.target.value)}
              aria-label="Filter by priority"
              className="h-9 w-full rounded-lg border border-[#E5E9F2] bg-white px-2.5 text-xs font-medium text-slate-700 focus:border-[#0041A8] focus:outline-none"
            >
              <option value="All">Priority: All</option>
              <option value="High">High</option>
              <option value="Medium">Medium</option>
              <option value="Low">Low</option>
            </select>
          </div>

          <div className="md:col-span-1">
            <button
              type="button"
              onClick={handleResetFilters}
              disabled={!hasActiveFilters}
              className="inline-flex h-9 w-full items-center justify-center gap-1 rounded-lg border border-[#E5E9F2] bg-white px-2 text-xs font-medium text-slate-600 transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-40"
              title="Reset filters"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              <span className="md:hidden">Reset</span>
            </button>
          </div>
        </div>
      </section>

      {/* Master-Detail Review Workspace */}
      <div className="grid grid-cols-1 items-start gap-5 xl:grid-cols-12">
        {/* Left: Flagged Queue */}
        <section className="rounded-2xl border border-[#E5E9F2] bg-white p-4 shadow-[0_1px_3px_rgba(15,23,42,0.04)] xl:col-span-5">
          <div className="mb-3 flex items-center justify-between text-xs text-slate-500">
            <span className="inline-flex items-center gap-1.5 font-medium text-slate-700">
              <Filter className="h-3.5 w-3.5 text-[#0041A8]" />
              Flagged Queue ({filteredQueue.length})
            </span>
            <span className="text-[11px] text-slate-400">Select item to review</span>
          </div>

          <div className="max-h-[680px] space-y-2.5 overflow-y-auto pr-1">
            {filteredQueue.length === 0 ? (
              <div className="rounded-xl border border-dashed border-slate-200 p-6 text-center text-xs text-slate-400">
                No flagged complaints match the selected filters.
              </div>
            ) : (
              filteredQueue.map((item) => {
                const isSelected = selectedComplaint && selectedComplaint.id === item.id;
                const decision = decisionsById[item.id];
                const sessionStatus = decision ? decision.status : 'Pending Review';
                const statusBadge =
                  SESSION_STATE_BADGE[sessionStatus] || SESSION_STATE_BADGE['Pending Review'];
                const priorityBadge =
                  PRIORITY_BADGE[item.priority] || PRIORITY_BADGE.Low;

                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleSelectComplaint(item)}
                    className={`w-full rounded-xl border p-3.5 text-left transition-all ${
                      isSelected
                        ? 'border-[#0041A8] bg-blue-50/50 ring-1 ring-[#0041A8]/20'
                        : 'border-[#E5E9F2] bg-white hover:border-slate-300 hover:bg-slate-50/70'
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span className="text-xs font-bold text-[#0041A8]">{item.id}</span>
                        <span
                          className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${priorityBadge}`}
                        >
                          {item.priority}
                        </span>
                        <span className="text-[11px] text-slate-400">{item.language}</span>
                      </div>
                      <span
                        className={`rounded-full border px-2 py-0.5 text-[10.5px] font-medium ${statusBadge}`}
                      >
                        {sessionStatus}
                      </span>
                    </div>

                    <p className="mt-1.5 line-clamp-2 text-[12.5px] font-medium text-slate-800">
                      {item.summary}
                    </p>

                    <div className="mt-2 flex flex-wrap items-center justify-between gap-1.5 text-[11px] text-slate-500">
                      <span>
                        Suggested: <strong className="text-slate-700">{item.mlPredictedDepartment}</strong>
                      </span>
                      <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10.5px] text-slate-600">
                        {item.reasonTags[0]}
                      </span>
                    </div>
                  </button>
                );
              })
            )}
          </div>
        </section>

        {/* Right: Detailed Review Workspace */}
        <section className="rounded-2xl border border-[#E5E9F2] bg-white p-5 shadow-[0_1px_3px_rgba(15,23,42,0.04)] xl:col-span-7">
          {!selectedComplaint ? (
            <div className="py-16 text-center text-xs text-slate-400">
              Select a complaint from the queue to open the review workspace.
            </div>
          ) : (
            <div className="space-y-4 text-[12.5px]">
              {/* Workspace Header */}
              <div className="flex flex-wrap items-start justify-between gap-3 border-b border-slate-100 pb-3.5">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h3 className="text-base font-bold text-slate-900">
                      {selectedComplaint.id} — Review Workspace
                    </h3>
                    <span
                      className={`rounded border px-2 py-0.5 text-[11px] font-medium ${
                        PRIORITY_BADGE[selectedComplaint.priority]
                      }`}
                    >
                      {selectedComplaint.priority} Priority
                    </span>
                  </div>
                  <p className="mt-1 text-[11.5px] text-slate-400">
                    {selectedComplaint.date} · Channel: {selectedComplaint.channel} · Language:{' '}
                    {selectedComplaint.language} · Synthetic Demo Record
                  </p>
                </div>

                <span className="inline-flex items-center gap-1 rounded-full border border-rose-200 bg-rose-50 px-2.5 py-1 text-[11px] font-semibold text-rose-700">
                  <ShieldAlert className="h-3.5 w-3.5" />
                  Human Review Required
                </span>
              </div>

              {/* Original Complaint */}
              <div>
                <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                  <FileText className="h-3.5 w-3.5 text-[#0041A8]" />
                  Original Complaint Text
                </div>
                <div className="rounded-xl border border-slate-200/80 bg-[#F8FAFC] p-3.5 text-[13.5px] leading-relaxed text-slate-900">
                  “{selectedComplaint.summary}”
                </div>
              </div>

              {/* ML Prediction + Uncalibrated Score + Rule Evidence */}
              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <div className="rounded-xl border border-[#E5E9F2] p-3">
                  <p className="text-[11px] font-medium text-slate-400">
                    ML-Predicted Department
                  </p>
                  <p className="mt-1 text-sm font-bold text-slate-900">
                    {selectedComplaint.mlPredictedDepartment}
                  </p>
                  <p className="mt-0.5 text-[11px] font-medium text-[#0041A8]">
                    {selectedComplaint.routingMethod}
                  </p>
                </div>

                <div className="rounded-xl border border-[#E5E9F2] p-3">
                  <p className="text-[11px] font-medium text-slate-400">
                    ML Score (Uncalibrated · Not Confidence)
                  </p>
                  <p className="mt-1 tabular-nums text-sm font-bold text-slate-900">
                    {selectedComplaint.mlScoreUncalibrated}
                  </p>
                  <p className="mt-0.5 text-[11px] text-slate-500">
                    Top-two margin:{' '}
                    <span className="tabular-nums font-medium">{selectedComplaint.scoreMargin}</span>
                  </p>
                </div>

                <div className="rounded-xl border border-[#E5E9F2] p-3">
                  <p className="mb-1 flex items-center gap-1 text-[11px] font-medium text-slate-400">
                    <Scale className="h-3 w-3 text-[#0041A8]" />
                    Rule Evidence
                  </p>
                  <p className="text-xs font-medium text-slate-800">
                    {selectedComplaint.ruleEvidence}
                  </p>
                </div>
              </div>

              {/* Alternatives + Review Reasons */}
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                <div>
                  <div className="mb-1.5 flex items-center justify-between">
                    <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                      <Sparkles className="h-3.5 w-3.5 text-[#0041A8]" />
                      Alternative Departments
                    </span>
                    <span className="text-[10.5px] text-slate-400">Uncalibrated</span>
                  </div>
                  <div className="space-y-2 rounded-xl border border-[#E5E9F2] p-3">
                    {(selectedComplaint.alternatives || []).map((alt) => {
                      const pct = Math.min(100, Math.round(parseFloat(alt.score) * 100));
                      return (
                        <div key={alt.department} className="space-y-1">
                          <div className="flex items-center justify-between text-xs">
                            <span className="font-medium text-slate-700">{alt.department}</span>
                            <span className="tabular-nums font-semibold text-slate-900">
                              {alt.score}
                            </span>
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

                <div>
                  <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-slate-500">
                    <AlertTriangle className="h-3.5 w-3.5 text-amber-500" />
                    Why Review Was Requested
                  </div>
                  <ul className="space-y-1.5 rounded-xl border border-[#E5E9F2] bg-[#F8FAFC] p-3 text-xs text-slate-700">
                    {(selectedComplaint.reviewReasons || [selectedComplaint.reviewReason]).map(
                      (reason, idx) => (
                        <li key={idx} className="flex items-start gap-2">
                          <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[#0041A8]" />
                          <span>{reason}</span>
                        </li>
                      )
                    )}
                  </ul>
                </div>
              </div>

              {/* Reviewer Decision Form */}
              <div className="rounded-xl border border-blue-100 bg-blue-50/35 p-4">
                <div className="mb-3 flex items-center justify-between">
                  <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-900">
                    <ClipboardCheck className="h-4 w-4 text-[#0041A8]" />
                    Staff Routing Decision (Demo Only)
                  </span>
                  <span className="text-[11px] text-slate-500">
                    Stored in React state only — not persisted to backend
                  </span>
                </div>

                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <div>
                    <label
                      htmlFor="review-final-dept"
                      className="mb-1 block text-[11.5px] font-medium text-slate-700"
                    >
                      Final Department
                    </label>
                    <select
                      id="review-final-dept"
                      value={finalDepartment}
                      onChange={(e) => {
                        setFinalDepartment(e.target.value);
                        setFormErrors((prev) => ({
                          ...prev,
                          finalDepartment: undefined,
                          reviewNote: undefined,
                          duplicate: undefined,
                        }));
                      }}
                      aria-invalid={Boolean(formErrors.finalDepartment)}
                      className={`h-9 w-full rounded-lg border bg-white px-3 text-xs font-medium text-slate-800 focus:outline-none ${
                        formErrors.finalDepartment
                          ? 'border-rose-400 focus:border-rose-500'
                          : 'border-[#E5E9F2] focus:border-[#0041A8]'
                      }`}
                    >
                      <option value="">— Select final department —</option>
                      {SELECTABLE_DEPARTMENTS.map((dept) => (
                        <option key={dept} value={dept}>
                          {dept}
                        </option>
                      ))}
                    </select>
                    {formErrors.finalDepartment && (
                      <p role="alert" className="mt-1 text-[11px] font-medium text-rose-600">
                        {formErrors.finalDepartment}
                      </p>
                    )}
                  </div>

                  <div>
                    <label
                      htmlFor="review-operator-id"
                      className="mb-1 block text-[11.5px] font-medium text-slate-700"
                    >
                      Reviewer ID (demo only — no real PII)
                    </label>
                    <input
                      id="review-operator-id"
                      type="text"
                      value={reviewerId}
                      onChange={(e) => {
                        setReviewerId(e.target.value);
                        setFormErrors((prev) => ({
                          ...prev,
                          reviewerId: undefined,
                          duplicate: undefined,
                        }));
                      }}
                      aria-invalid={Boolean(formErrors.reviewerId)}
                      placeholder="e.g. demo-reviewer-1"
                      className={`h-9 w-full rounded-lg border bg-white px-3 text-xs text-slate-800 placeholder:text-slate-400 focus:outline-none ${
                        formErrors.reviewerId
                          ? 'border-rose-400 focus:border-rose-500'
                          : 'border-[#E5E9F2] focus:border-[#0041A8]'
                      }`}
                    />
                    {formErrors.reviewerId && (
                      <p role="alert" className="mt-1 text-[11px] font-medium text-rose-600">
                        {formErrors.reviewerId}
                      </p>
                    )}
                  </div>
                </div>

                <div className="mt-3">
                  <label
                    htmlFor="review-notes"
                    className="mb-1 block text-[11.5px] font-medium text-slate-700"
                  >
                    {finalDepartment &&
                    finalDepartment !== selectedComplaint.mlPredictedDepartment ? (
                      <span>
                        Review Notes{' '}
                        <span className="font-semibold text-[#0041A8]">
                          (required — differs from AI suggestion &ldquo;
                          {selectedComplaint.mlPredictedDepartment}&rdquo;)
                        </span>
                      </span>
                    ) : (
                      'Review Notes (optional)'
                    )}
                  </label>
                  <textarea
                    id="review-notes"
                    rows={2}
                    value={reviewNote}
                    onChange={(e) => {
                      setReviewNote(e.target.value);
                      setFormErrors((prev) => ({
                        ...prev,
                        reviewNote: undefined,
                        duplicate: undefined,
                      }));
                    }}
                    aria-invalid={Boolean(formErrors.reviewNote)}
                    placeholder="Reason for confirmation, department override, or further inspection..."
                    className={`w-full rounded-lg border bg-white p-2.5 text-xs text-slate-800 placeholder:text-slate-400 focus:outline-none ${
                      formErrors.reviewNote
                        ? 'border-rose-400 focus:border-rose-500'
                        : 'border-[#E5E9F2] focus:border-[#0041A8]'
                    }`}
                  />
                  {formErrors.reviewNote && (
                    <p role="alert" className="mt-1 text-[11px] font-medium text-rose-600">
                      {formErrors.reviewNote}
                    </p>
                  )}
                </div>

                {formErrors.duplicate && (
                  <div
                    role="alert"
                    className="mt-2.5 flex items-start gap-2 rounded-lg border border-amber-300 bg-amber-50 px-3 py-2 text-xs font-medium text-amber-800"
                  >
                    <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-600" />
                    <span>{formErrors.duplicate}</span>
                  </div>
                )}

                <div className="mt-3.5 flex flex-wrap items-center gap-2.5">
                  <button
                    type="button"
                    onClick={() => handleDecision(ACTION_CONFIRMED)}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-[#0041A8] px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-[#0A4FBE]"
                  >
                    <CheckCircle2 className="h-3.5 w-3.5" />
                    Confirm Decision
                  </button>
                  <button
                    type="button"
                    onClick={() => handleDecision(ACTION_RETURNED)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-amber-300 bg-amber-50 px-4 py-2 text-xs font-semibold text-amber-800 transition-colors hover:bg-amber-100"
                  >
                    <AlertTriangle className="h-3.5 w-3.5" />
                    Return for Further Review
                  </button>
                </div>
              </div>

              {/* Confirmation Summary */}
              {activeDecision && (
                <div
                  role="status"
                  className={`rounded-xl border p-4 ${
                    activeDecision.status === 'Confirmed (Demo)'
                      ? 'border-emerald-200 bg-emerald-50/70'
                      : 'border-amber-200 bg-amber-50/70'
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="inline-flex items-center gap-1.5 text-xs font-bold text-slate-900">
                      <CheckCircle2
                        className={`h-4 w-4 ${
                          activeDecision.status === 'Confirmed (Demo)'
                            ? 'text-emerald-600'
                            : 'text-amber-600'
                        }`}
                      />
                      {activeDecision.status} — {activeDecision.complaintId}
                    </span>
                    <span className="text-[11px] text-slate-500">
                      Recorded in session at {activeDecision.timestamp}
                    </span>
                  </div>

                  <div className="mt-2 grid grid-cols-1 gap-2 text-xs text-slate-700 sm:grid-cols-3">
                    <div>
                      <span className="text-slate-500">ML Suggestion:</span>{' '}
                      <strong>{activeDecision.mlPredictedDepartment}</strong>
                    </div>
                    <div>
                      <span className="text-slate-500">Final Department:</span>{' '}
                      <strong>{activeDecision.finalDepartment}</strong>
                      {activeDecision.overrodeMl && (
                        <span className="ml-1.5 rounded bg-blue-100 px-1.5 py-0.5 text-[10px] font-semibold text-[#0041A8]">
                          Overrode ML
                        </span>
                      )}
                    </div>
                    <div>
                      <span className="text-slate-500">Reviewer ID:</span>{' '}
                      <strong>{activeDecision.reviewerId}</strong>
                    </div>
                  </div>

                  <p className="mt-1.5 text-xs text-slate-600">
                    <span className="font-medium text-slate-700">Review Note:</span>{' '}
                    {activeDecision.reviewNote || 'None provided.'}
                  </p>
                  <p className="mt-2 border-t border-slate-200/70 pt-2 text-[11px] font-medium text-slate-500">
                    Demo summary only: this action is held in temporary React state and is not persistently saved to disk or sent to any government system.
                  </p>
                </div>
              )}
            </div>
          )}
        </section>
      </div>

      <footer className="flex flex-wrap items-center justify-between gap-2 pt-1 text-[11px] text-slate-400">
        <span>
          CivicAI v0.9-dev · Human Review Center (Synthetic demo data · No persistence or backend API connected)
        </span>
        <span>
          ML scores are uncalibrated; human staff confirmation is mandatory for every final route.
        </span>
      </footer>
    </div>
  );
}
