import React, { useCallback, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  Info,
  Loader2,
  RefreshCw,
  RotateCcw,
  Send,
} from 'lucide-react';
import ApiHealthStatus from './ApiHealthStatus';
import ClassificationExplainabilityPanel from './ClassificationExplainabilityPanel';
import { API_BASE_URL, USE_MOCK_API } from '../services/api';
import { classifyComplaint } from '../services/complaintService';
import { useAsyncAction } from '../hooks/useAsyncAction';
import {
  DEFAULT_CLASSIFY_THRESHOLDS,
  MAX_COMPLAINT_LENGTH,
  SOURCE_CHANNELS,
  classifyErrorDetails,
  normalizeClassificationResult,
  validateClassificationForm,
} from '../utils/complaintClassification';

const SAMPLE_COMPLAINTS = [
  'Garbage has not been collected from our street.',
  'There is no water supply today',
  'The drain is overflowing onto the road.',
  'There is a problem near my house.',
];

export default function ComplaintClassifyPage({ apiHealth, onBackToDashboard }) {
  const [subTab, setSubTab] = useState('classify');
  const [useMockMode, setUseMockMode] = useState(USE_MOCK_API);
  const [complaintText, setComplaintText] = useState('');
  const [sourceChannel, setSourceChannel] = useState('Portal');
  const [threshold, setThreshold] = useState(String(DEFAULT_CLASSIFY_THRESHOLDS.threshold));
  const [marginThreshold, setMarginThreshold] = useState(
    String(DEFAULT_CLASSIFY_THRESHOLDS.marginThreshold)
  );
  const [fieldErrors, setFieldErrors] = useState({});
  const [lastSubmittedText, setLastSubmittedText] = useState('');
  const [classificationResult, setClassificationResult] = useState(null);
  const [apiError, setApiError] = useState(null);

  const runClassify = useCallback(async ({ payload, useMock }) => {
    const response = await classifyComplaint(payload, { useMock });
    return normalizeClassificationResult(response, { requestedMock: useMock });
  }, []);

  const { loading, execute, reset } = useAsyncAction(runClassify);

  const submitClassification = async (event) => {
    if (event) event.preventDefault();

    const validation = validateClassificationForm({
      complaintText,
      threshold,
      marginThreshold,
      sourceChannel,
    });

    if (!validation.valid) {
      setFieldErrors(validation.errors);
      setApiError(null);
      return;
    }

    setFieldErrors({});
    setApiError(null);
    setClassificationResult(null);
    setLastSubmittedText(validation.payload.complaintText.trim());

    try {
      const normalized = await execute({
        payload: validation.payload,
        useMock: useMockMode,
      });
      setClassificationResult(normalized);
    } catch (err) {
      setApiError(classifyErrorDetails(err));
    }
  };

  const handleClear = () => {
    reset();
    setComplaintText('');
    setSourceChannel('Portal');
    setThreshold(String(DEFAULT_CLASSIFY_THRESHOLDS.threshold));
    setMarginThreshold(String(DEFAULT_CLASSIFY_THRESHOLDS.marginThreshold));
    setFieldErrors({});
    setApiError(null);
    setClassificationResult(null);
    setLastSubmittedText('');
  };

  const handleModeChange = (nextMock) => {
    setUseMockMode(nextMock);
    setApiError(null);
    setClassificationResult(null);
    reset();
  };

  return (
    <div className="space-y-4">
      <ApiHealthStatus health={apiHealth} onRetry={apiHealth.retry} />

      <div className="rounded-2xl border border-[#E5E9F2] bg-white p-4 shadow-[0_1px_3px_rgba(15,23,42,0.04)] sm:p-6">
        {/* Tabs matching the reference CivicAI layout */}
        <div className="mb-5 flex flex-wrap items-center justify-between gap-3 border-b border-slate-200">
          <div className="flex gap-6 text-sm">
            {[
              { id: 'classify', label: 'Classify Complaint' },
              { id: 'policy', label: 'Routing Policy Info' },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setSubTab(tab.id)}
                className={`border-b-2 pb-3 font-medium transition-colors ${
                  subTab === tab.id
                    ? 'border-[#0041A8] text-slate-900'
                    : 'border-transparent text-slate-400 hover:text-slate-600'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          <span className="mb-2 inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] font-medium text-slate-600">
            <Info className="h-3.5 w-3.5 text-[#0041A8]" aria-hidden="true" />
            Endpoint: <code className="font-mono">POST /complaints/classify</code>
          </span>
        </div>

        {subTab === 'classify' ? (
          <div className="space-y-5">
            {/* Scope & Explicit Mode Banner */}
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-blue-100 bg-blue-50/55 p-3.5 text-xs text-slate-700">
              <div className="flex min-w-0 items-start gap-2.5">
                <Info className="mt-0.5 h-4 w-4 shrink-0 text-[#0041A8]" aria-hidden="true" />
                <div>
                  <p className="font-semibold text-slate-900">
                    Classification Only — Not Permanently Saved or Assigned
                  </p>
                  <p className="mt-0.5 leading-relaxed text-slate-600">
                    Runs the existing hybrid rules + TF-IDF/Logistic Regression engine to suggest a
                    department for human review. Avoid entering real personal information (PII).
                  </p>
                </div>
              </div>

              {/* Explicit Live vs Mock Selector */}
              <div
                className="inline-flex shrink-0 rounded-lg border border-[#E5E9F2] bg-white p-0.5"
                role="group"
                aria-label="Classification request mode"
              >
                <button
                  type="button"
                  onClick={() => handleModeChange(false)}
                  className={`rounded-md px-2.5 py-1 text-[11.5px] font-semibold transition-colors ${
                    !useMockMode
                      ? 'bg-[#0041A8] text-white'
                      : 'text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  Live FastAPI
                </button>
                <button
                  type="button"
                  onClick={() => handleModeChange(true)}
                  className={`rounded-md px-2.5 py-1 text-[11.5px] font-semibold transition-colors ${
                    useMockMode
                      ? 'bg-amber-500 text-white'
                      : 'text-slate-600 hover:bg-slate-50'
                  }`}
                >
                  Mock Demo
                </button>
              </div>
            </div>

            {!useMockMode && apiHealth?.status === 'disconnected' && (
              <div className="flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50/70 px-3.5 py-2.5 text-xs text-rose-800">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" aria-hidden="true" />
                <span>
                  Live FastAPI mode is active, but the backend health check reports{' '}
                  <strong>Disconnected</strong>. Submitting will attempt the real request to{' '}
                  <code className="font-mono">{API_BASE_URL}/complaints/classify</code> with no
                  mock fallback.
                </span>
              </div>
            )}

            <form onSubmit={submitClassification} noValidate className="space-y-4">
              {/* Complaint Text */}
              <div>
                <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
                  <label
                    htmlFor="classify-complaint-text"
                    className="text-xs font-semibold text-slate-800"
                  >
                    Complaint Description <span className="text-rose-500">*</span>
                  </label>
                  <span
                    className={`tabular-nums text-[11px] ${
                      complaintText.length > MAX_COMPLAINT_LENGTH
                        ? 'font-semibold text-rose-600'
                        : 'text-slate-400'
                    }`}
                  >
                    {complaintText.length} / {MAX_COMPLAINT_LENGTH}
                  </span>
                </div>
                <textarea
                  id="classify-complaint-text"
                  rows={4}
                  value={complaintText}
                  onChange={(e) => {
                    setComplaintText(e.target.value);
                    if (fieldErrors.complaintText) {
                      setFieldErrors((prev) => ({ ...prev, complaintText: undefined }));
                    }
                  }}
                  aria-invalid={Boolean(fieldErrors.complaintText)}
                  placeholder="Describe the civic grievance in English, Hinglish, or Hindi (synthetic test text recommended)..."
                  className={`w-full rounded-xl border bg-[#F8FAFC] p-3 text-[13px] leading-relaxed text-slate-900 placeholder:text-slate-400 focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#0041A8]/10 ${
                    fieldErrors.complaintText
                      ? 'border-rose-400 focus:border-rose-500'
                      : 'border-[#E5E9F2] focus:border-[#0041A8]'
                  }`}
                />
                {fieldErrors.complaintText && (
                  <p role="alert" className="mt-1 text-[11.5px] font-medium text-rose-600">
                    {fieldErrors.complaintText}
                  </p>
                )}

                {/* Quick synthetic test prompts */}
                <div className="mt-2 flex flex-wrap items-center gap-1.5">
                  <span className="text-[11px] text-slate-400">Synthetic samples:</span>
                  {SAMPLE_COMPLAINTS.map((sample) => (
                    <button
                      key={sample}
                      type="button"
                      onClick={() => {
                        setComplaintText(sample);
                        setFieldErrors((prev) => ({ ...prev, complaintText: undefined }));
                      }}
                      className="rounded-full border border-[#E5E9F2] bg-white px-2.5 py-0.5 text-[11px] text-slate-600 transition-colors hover:border-[#0041A8]/40 hover:text-[#0041A8]"
                    >
                      {sample.length > 34 ? `${sample.slice(0, 34)}…` : sample}
                    </button>
                  ))}
                </div>
              </div>

              {/* Intake Metadata & Review Thresholds */}
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
                <div>
                  <label
                    htmlFor="classify-source-channel"
                    className="mb-1 block text-xs font-semibold text-slate-700"
                  >
                    Source Channel (optional)
                  </label>
                  <select
                    id="classify-source-channel"
                    value={sourceChannel}
                    onChange={(e) => setSourceChannel(e.target.value)}
                    className="h-9 w-full rounded-lg border border-[#E5E9F2] bg-white px-3 text-xs font-medium text-slate-800 focus:border-[#0041A8] focus:outline-none"
                  >
                    <option value="">— Omit channel —</option>
                    {SOURCE_CHANNELS.map((ch) => (
                      <option key={ch} value={ch}>
                        {ch}
                      </option>
                    ))}
                  </select>
                  {fieldErrors.sourceChannel && (
                    <p role="alert" className="mt-1 text-[11px] font-medium text-rose-600">
                      {fieldErrors.sourceChannel}
                    </p>
                  )}
                </div>

                <div>
                  <label
                    htmlFor="classify-threshold"
                    className="mb-1 block text-xs font-semibold text-slate-700"
                  >
                    Review Score Threshold (0–1)
                  </label>
                  <input
                    id="classify-threshold"
                    type="number"
                    step="0.05"
                    min="0"
                    max="1"
                    value={threshold}
                    onChange={(e) => {
                      setThreshold(e.target.value);
                      if (fieldErrors.threshold) {
                        setFieldErrors((prev) => ({ ...prev, threshold: undefined }));
                      }
                    }}
                    aria-invalid={Boolean(fieldErrors.threshold)}
                    className={`h-9 w-full rounded-lg border bg-white px-3 text-xs tabular-nums text-slate-800 focus:outline-none ${
                      fieldErrors.threshold
                        ? 'border-rose-400 focus:border-rose-500'
                        : 'border-[#E5E9F2] focus:border-[#0041A8]'
                    }`}
                  />
                  {fieldErrors.threshold && (
                    <p role="alert" className="mt-1 text-[11px] font-medium text-rose-600">
                      {fieldErrors.threshold}
                    </p>
                  )}
                </div>

                <div>
                  <label
                    htmlFor="classify-margin-threshold"
                    className="mb-1 block text-xs font-semibold text-slate-700"
                  >
                    Top-Two Margin Threshold (0–1)
                  </label>
                  <input
                    id="classify-margin-threshold"
                    type="number"
                    step="0.05"
                    min="0"
                    max="1"
                    value={marginThreshold}
                    onChange={(e) => {
                      setMarginThreshold(e.target.value);
                      if (fieldErrors.marginThreshold) {
                        setFieldErrors((prev) => ({ ...prev, marginThreshold: undefined }));
                      }
                    }}
                    aria-invalid={Boolean(fieldErrors.marginThreshold)}
                    className={`h-9 w-full rounded-lg border bg-white px-3 text-xs tabular-nums text-slate-800 focus:outline-none ${
                      fieldErrors.marginThreshold
                        ? 'border-rose-400 focus:border-rose-500'
                        : 'border-[#E5E9F2] focus:border-[#0041A8]'
                    }`}
                  />
                  {fieldErrors.marginThreshold && (
                    <p role="alert" className="mt-1 text-[11px] font-medium text-rose-600">
                      {fieldErrors.marginThreshold}
                    </p>
                  )}
                </div>
              </div>

              {/* Action Controls */}
              <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-4">
                <div className="flex flex-wrap items-center gap-2.5">
                  <button
                    type="submit"
                    disabled={loading}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-[#0041A8] px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-[#0A4FBE] disabled:cursor-not-allowed disabled:opacity-70"
                  >
                    {loading ? (
                      <>
                        <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
                        Classifying...
                      </>
                    ) : (
                      <>
                        <Send className="h-3.5 w-3.5" aria-hidden="true" />
                        {useMockMode ? 'Run Mock Demo Classification' : 'Classify via Live API'}
                      </>
                    )}
                  </button>

                  <button
                    type="button"
                    onClick={handleClear}
                    disabled={loading}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-[#E5E9F2] bg-white px-3.5 py-2 text-xs font-medium text-slate-700 transition-colors hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-60"
                  >
                    <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                    Clear
                  </button>
                </div>

                <span className="text-[11px] text-slate-500">
                  {useMockMode
                    ? 'Mode: Mock Demo (no backend request will be sent)'
                    : `Target: ${API_BASE_URL}/complaints/classify`}
                </span>
              </div>
            </form>

            {/* Error State (Timeout / Network / Validation / Invalid Response / 503 / 500) */}
            {apiError && (
              <div
                role="alert"
                className="flex flex-wrap items-start justify-between gap-3 rounded-xl border border-rose-200 bg-rose-50/80 p-4 text-xs text-rose-900"
              >
                <div className="flex min-w-0 items-start gap-2.5">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" aria-hidden="true" />
                  <div className="min-w-0">
                    <p className="font-semibold">{apiError.title}</p>
                    <p className="mt-0.5 break-words leading-relaxed text-rose-800">
                      {apiError.message}
                    </p>
                    {Array.isArray(apiError.details) && apiError.details.length > 0 && (
                      <ul className="mt-1.5 list-disc pl-4 text-[11px] text-rose-800">
                        {apiError.details.map((detail, idx) => (
                          <li key={idx} className="break-words">
                            {Array.isArray(detail.loc) ? `${detail.loc.join('.')}: ` : ''}
                            {detail.msg}
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                </div>
                {apiError.canRetry && (
                  <button
                    type="button"
                    onClick={() => submitClassification()}
                    disabled={loading}
                    className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-rose-300 bg-white px-3 py-1.5 text-xs font-semibold text-rose-700 hover:bg-rose-50 disabled:opacity-60"
                  >
                    <RefreshCw className="h-3.5 w-3.5" aria-hidden="true" />
                    Retry
                  </button>
                )}
              </div>
            )}
          </div>
        ) : (
          <div className="space-y-4 text-xs text-slate-700">
            <div className="rounded-xl border border-[#E5E9F2] bg-[#F8FAFC] p-4">
              <h3 className="text-sm font-semibold text-slate-900">Backend Contract &amp; Scope</h3>
              <ul className="mt-2 space-y-1.5 leading-relaxed">
                <li>
                  • Uses FastAPI <code className="font-mono">POST /complaints/classify</code> backed
                  by <code className="font-mono">routing/engine.py</code> and{' '}
                  <code className="font-mono">routing/explainability.py</code>.
                </li>
                <li>
                  • Default review thresholds: score <code className="font-mono">0.55</code>,
                  top-two margin <code className="font-mono">0.10</code>. Model scores are
                  uncalibrated softmax outputs, not real-world confidence.
                </li>
                <li>
                  • No database or ticket-persistence endpoint exists yet; this UI classifies text
                  only and never records permanent department assignments.
                </li>
                <li>
                  • Trained on the 48-row synthetic demo dataset (
                  <code className="font-mono">synthetic_grievance_dataset_v0_7.csv</code>).
                </li>
              </ul>
            </div>

            <button
              type="button"
              onClick={onBackToDashboard}
              className="inline-flex items-center gap-1.5 rounded-lg bg-[#0041A8] px-4 py-2 text-xs font-semibold text-white hover:bg-[#0A4FBE]"
            >
              Back to Dashboard
              <ArrowRight className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
        )}
      </div>

      {subTab === 'classify' && classificationResult && (
        <ClassificationExplainabilityPanel
          result={classificationResult}
          submittedText={lastSubmittedText}
        />
      )}

      <footer className="flex flex-wrap items-center justify-between gap-2 pt-1 text-[11px] text-slate-400">
        <span>
          CivicAI v0.9-dev · Complaint Classification Workflow (Classification only — no persistence)
        </span>
        <span>
          ML scores are uncalibrated; staff confirmation is mandatory for every final route.
        </span>
      </footer>
    </div>
  );
}
