import React from 'react';
import {
  AlertTriangle,
  BrainCircuit,
  CheckCircle2,
  Database,
  FileText,
  Scale,
  Server,
  ShieldAlert,
  Sparkles,
} from 'lucide-react';
import {
  formatAgreementStatus,
  formatDepartmentLabel,
  formatScorePercent,
} from '../utils/complaintClassification';

function formatScore(score) {
  return typeof score === 'number' && Number.isFinite(score) ? score.toFixed(3) : '—';
}

export default function ClassificationExplainabilityPanel({ result, submittedText }) {
  const explanation = result.explanation;
  const ruleEvidence = explanation?.ruleEvidence;
  const mlEvidence = explanation?.mlEvidence;
  const agreement = explanation?.ruleMlAgreement;
  const humanReview = explanation?.humanReview;

  const matchedRules = Array.isArray(ruleEvidence?.matched_rules)
    ? ruleEvidence.matched_rules
    : result.ruleCandidates
      ? Object.entries(result.ruleCandidates).map(([rule_name, matched_phrases]) => ({
          rule_name,
          matched_phrases,
        }))
      : [];

  const vagueMatched = Array.isArray(ruleEvidence?.vague_phrases_matched)
    ? ruleEvidence.vague_phrases_matched
    : [];

  const contributions = Array.isArray(mlEvidence?.top_feature_contributions)
    ? mlEvidence.top_feature_contributions
    : [];

  const reviewReasons = Array.isArray(humanReview?.reasons) ? humanReview.reasons : [];
  const topAlternatives = Array.isArray(result.topAlternatives) ? result.topAlternatives : [];
  const lowScoreSignals = result.lowScoreSignals || { isLowScore: false, reasons: [] };

  const scoreMargin =
    typeof mlEvidence?.score_margin === 'number' && Number.isFinite(mlEvidence.score_margin)
      ? mlEvidence.score_margin
      : null;

  return (
    <section
      aria-label="AI classification explainability"
      className="space-y-4 rounded-2xl border border-[#E5E9F2] bg-white p-4 shadow-[0_1px_3px_rgba(15,23,42,0.04)] sm:p-5"
    >
      {/* Header with explicit Live vs Mock badge */}
      <div className="flex flex-wrap items-start justify-between gap-2.5 border-b border-slate-100 pb-3.5">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-[15px] font-semibold text-slate-900">
              {result.isMock
                ? 'Mock Demo Classification Result'
                : 'Live FastAPI Classification Result'}
            </h3>
            <span
              className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[10.5px] font-semibold ${
                result.isMock
                  ? 'border-amber-200 bg-amber-50 text-amber-800'
                  : 'border-emerald-200 bg-emerald-50 text-emerald-700'
              }`}
            >
              {result.isMock ? (
                <>
                  <Database className="h-3 w-3" aria-hidden="true" />
                  Mock Demo (No Live API Call)
                </>
              ) : (
                <>
                  <Server className="h-3 w-3" aria-hidden="true" />
                  Live API Response
                </>
              )}
            </span>
          </div>
          <p className="mt-1 text-[11.5px] text-slate-500">
            Classification only — this complaint was <strong>not</strong> permanently submitted,
            stored, or assigned to any department.
          </p>
        </div>

        {(result.modelVersion || result.appVersion) && (
          <span className="shrink-0 rounded-md border border-[#E5E9F2] bg-slate-50 px-2 py-1 text-[10.5px] font-medium text-slate-600">
            {result.modelVersion || result.appVersion}
          </span>
        )}
      </div>

      {/* Human-Review Indicator */}
      {result.reviewRequired ? (
        <div
          role="status"
          className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50/75 p-3.5"
        >
          <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" aria-hidden="true" />
          <div className="min-w-0">
            <p className="text-xs font-semibold text-rose-800">Human Review Required</p>
            <p className="mt-0.5 text-[11.5px] text-rose-700/90">
              Do not treat this prediction as final. Staff confirmation is required before routing
              or dispatch.
            </p>
          </div>
        </div>
      ) : (
        <div
          role="status"
          className="flex items-start gap-2.5 rounded-xl border border-emerald-200 bg-emerald-50/75 p-3.5"
        >
          <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" aria-hidden="true" />
          <div className="min-w-0">
            <p className="text-xs font-semibold text-emerald-800">
              No Extra Review Trigger Fired
            </p>
            <p className="mt-0.5 text-[11.5px] text-emerald-700/90">
              Recommendation only. Human staff confirmation remains mandatory for every final route.
            </p>
          </div>
        </div>
      )}

      {/* Backend-Driven Low-Score Warning (zero arbitrary frontend thresholds) */}
      {lowScoreSignals.isLowScore && (
        <div
          role="status"
          className="flex items-start gap-2.5 rounded-xl border border-amber-200 bg-amber-50/80 p-3.5"
        >
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" aria-hidden="true" />
          <div className="min-w-0 text-xs text-amber-900">
            <p className="font-semibold">
              {result.scoreIsCalibrated === false
                ? 'Low Uncalibrated Model Score Warning'
                : 'Low Model Confidence Warning'}
            </p>
            {lowScoreSignals.reasons.length > 0 ? (
              <ul className="mt-1 space-y-0.5 text-[11.5px] text-amber-800">
                {lowScoreSignals.reasons.map((item, idx) => (
                  <li key={`${item.code}-${idx}`} className="break-words">
                    {item.detail}
                  </li>
                ))}
              </ul>
            ) : (
              <p className="mt-0.5 text-[11.5px] text-amber-800">
                Backend policy flagged this prediction for score-related review (
                {[
                  lowScoreSignals.isBelowThreshold ? 'below_review_threshold' : null,
                  lowScoreSignals.isCloseMargin ? 'top_two_model_scores_close' : null,
                ]
                  .filter(Boolean)
                  .join(', ')}
                ).
              </p>
            )}
          </div>
        </div>
      )}

      {/* Classified Text Echo */}
      <div className="rounded-xl border border-slate-200/80 bg-[#F8FAFC] p-3 text-[12.5px] text-slate-700">
        <div className="mb-1 flex flex-wrap items-center gap-1.5 text-[10.5px] font-semibold uppercase tracking-wide text-slate-400">
          <FileText className="h-3 w-3 text-[#0041A8]" aria-hidden="true" />
          Classified Text
          {result.sourceChannel && (
            <span className="rounded bg-white px-1.5 py-0.5 text-[10px] font-medium normal-case text-slate-500 ring-1 ring-slate-200">
              Channel: {result.sourceChannel}
            </span>
          )}
        </div>
        <p className="break-words leading-relaxed text-slate-800">“{submittedText}”</p>
      </div>

      {/* Primary Prediction Summary Grid */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
        <div className="rounded-xl border border-[#E5E9F2] p-3.5">
          <p className="text-[11px] font-medium text-slate-400">Predicted Department</p>
          <p className="mt-1 break-words text-base font-bold text-slate-900">
            {result.predictedDepartmentDisplay}
          </p>
          {result.suggestedLabel && (
            <p className="mt-0.5 font-mono text-[10.5px] text-slate-400">
              {result.suggestedLabel}
            </p>
          )}
        </div>

        <div className="rounded-xl border border-[#E5E9F2] p-3.5">
          <p className="text-[11px] font-medium text-slate-400">
            {result.scoreIsCalibrated === false
              ? 'Model Score (Uncalibrated · Not Confidence)'
              : result.scoreIsCalibrated === true
                ? 'Model Confidence'
                : 'Model Score'}
          </p>
          <div className="mt-1 flex flex-wrap items-baseline gap-2">
            <span className="tabular-nums text-base font-bold text-slate-900">
              {result.scorePercent || '—'}
            </span>
            {result.score !== null && (
              <span className="tabular-nums text-[11.5px] text-slate-500">
                (raw {formatScore(result.score)})
              </span>
            )}
          </div>
          {scoreMargin !== null && (
            <p className="mt-0.5 text-[11px] text-slate-500">
              Top-two margin:{' '}
              <span className="tabular-nums font-medium">
                {formatScorePercent(scoreMargin)} ({formatScore(scoreMargin)})
              </span>
            </p>
          )}
        </div>

        <div className="rounded-xl border border-[#E5E9F2] p-3.5 sm:col-span-2 lg:col-span-1">
          <p className="text-[11px] font-medium text-slate-400">Routing Method</p>
          <p className="mt-1 break-words text-base font-bold text-[#0041A8]">
            {result.routingMethodDisplay || 'Not returned'}
          </p>
          {result.routingMethodRaw && (
            <p className="mt-0.5 font-mono text-[10.5px] text-slate-400">
              {result.routingMethodRaw}
            </p>
          )}
        </div>
      </div>

      {/* Explainability Breakdown (strictly backend-returned evidence) */}
      {explanation ? (
        <div className="space-y-3 border-t border-slate-100 pt-3.5 text-[12.5px]">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="inline-flex items-center gap-1.5 text-[11.5px] font-semibold uppercase tracking-wide text-slate-600">
              <Sparkles className="h-3.5 w-3.5 text-[#0041A8]" aria-hidden="true" />
              Evidence-Based Explanation
            </span>
            {explanation.evidenceNature && (
              <span className="text-[10.5px] text-slate-400">
                Model &amp; rule evidence — not causal proof
              </span>
            )}
          </div>

          {explanation.summary && (
            <p className="rounded-lg border border-blue-100 bg-blue-50/50 px-3.5 py-2.5 text-xs leading-relaxed text-slate-700">
              {explanation.summary}
            </p>
          )}

          {/* Top 3 Probability-Backed Predictions + Rule/ML Agreement */}
          <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
            <div className="rounded-xl border border-[#E5E9F2] p-3.5">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-1 text-[11px]">
                <span className="font-semibold text-slate-700">
                  Top 3 Model Predictions
                </span>
                {result.hasProbabilityOutput && result.scoreIsCalibrated === false && (
                  <span className="text-[10.5px] text-slate-400">
                    Uncalibrated scores
                  </span>
                )}
              </div>

              {result.hasProbabilityOutput ? (
                <div className="space-y-2.5">
                  {topAlternatives.map((alt) => {
                    const widthPct = Math.max(2, Math.min(100, Math.round(alt.score * 100)));
                    return (
                      <div key={alt.label} className="space-y-1">
                        <div className="flex items-center justify-between gap-2 text-xs">
                          <div className="flex min-w-0 items-center gap-1.5">
                            <span
                              className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                                alt.isTopPrediction
                                  ? 'bg-[#0041A8] text-white'
                                  : 'bg-slate-100 text-slate-600'
                              }`}
                            >
                              #{alt.rank}
                            </span>
                            <span className="truncate font-medium text-slate-800">
                              {alt.displayLabel}
                            </span>
                          </div>
                          <span className="shrink-0 tabular-nums font-semibold text-slate-900">
                            {alt.scorePercent}{' '}
                            <span className="font-normal text-slate-400">
                              ({formatScore(alt.score)})
                            </span>
                          </span>
                        </div>
                        <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
                          <div
                            className={`h-full rounded-full ${
                              alt.isTopPrediction ? 'bg-[#0041A8]' : 'bg-sky-400'
                            }`}
                            style={{ width: `${widthPct}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              ) : (
                <p className="text-xs text-slate-500">
                  Probability-based alternative predictions were not returned for this response.
                </p>
              )}
            </div>

            <div className="rounded-xl border border-[#E5E9F2] p-3.5">
              <p className="mb-1.5 flex items-center gap-1.5 text-[11px] font-semibold text-slate-700">
                <BrainCircuit className="h-3.5 w-3.5 text-[#0041A8]" aria-hidden="true" />
                Rule / ML Agreement
              </p>
              {agreement ? (
                <div className="space-y-1.5 text-xs">
                  <span
                    className={`inline-flex rounded-full border px-2 py-0.5 text-[10.5px] font-semibold ${
                      agreement.agree === true
                        ? 'border-emerald-200 bg-emerald-50 text-emerald-700'
                        : agreement.agree === false
                          ? 'border-rose-200 bg-rose-50 text-rose-700'
                          : 'border-slate-200 bg-slate-50 text-slate-600'
                    }`}
                  >
                    {formatAgreementStatus(agreement.status)}
                  </span>
                  <p className="break-words pt-0.5 leading-relaxed text-slate-600">
                    {agreement.detail}
                  </p>
                </div>
              ) : (
                <p className="text-xs text-slate-500">Agreement information not returned.</p>
              )}
            </div>
          </div>

          {/* Rule Evidence + Top TF-IDF Token Contributions */}
          <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
            <div className="rounded-xl border border-[#E5E9F2] p-3.5">
              <p className="mb-1.5 flex items-center gap-1.5 text-[11px] font-semibold text-slate-700">
                <Scale className="h-3.5 w-3.5 text-[#0041A8]" aria-hidden="true" />
                Rule Evidence
              </p>
              {matchedRules.length > 0 ? (
                <ul className="space-y-1 text-xs text-slate-700">
                  {matchedRules.map((rule) => (
                    <li key={rule.rule_name} className="break-words">
                      <span className="font-semibold text-slate-900">
                        {formatDepartmentLabel(rule.rule_name)}
                      </span>
                      {': '}
                      <span className="text-slate-600">
                        {(rule.matched_phrases || []).join(', ')}
                      </span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-xs text-slate-500">No configured rule phrase matched.</p>
              )}
              {vagueMatched.length > 0 && (
                <p className="mt-2 rounded bg-amber-50 px-2 py-1 text-[11px] text-amber-800">
                  Vague phrases matched: {vagueMatched.join(', ')}
                </p>
              )}
            </div>

            <div className="rounded-xl border border-[#E5E9F2] p-3.5">
              <p className="mb-1.5 text-[11px] font-semibold text-slate-700">
                Top TF-IDF Token Contributions
              </p>
              {contributions.length > 0 ? (
                <ul className="space-y-1.5 text-xs">
                  {contributions.map((item) => (
                    <li
                      key={item.feature}
                      className="flex items-center justify-between gap-2 rounded bg-[#F8FAFC] px-2 py-1"
                    >
                      <span className="truncate font-mono text-[11px] text-slate-800">
                        {item.feature}
                      </span>
                      <span
                        className={`shrink-0 tabular-nums text-[11px] font-semibold ${
                          item.direction === 'supports_predicted_department'
                            ? 'text-emerald-700'
                            : 'text-rose-700'
                        }`}
                      >
                        {item.contribution >= 0 ? '+' : ''}
                        {item.contribution.toFixed(4)}
                      </span>
                    </li>
                  ))}
                </ul>
              ) : (
                <p className="text-xs text-slate-500">
                  {mlEvidence?.evidence_note || 'No token contributions returned.'}
                </p>
              )}
              {contributions.length > 0 && mlEvidence?.evidence_note && (
                <p className="mt-2 text-[10.5px] leading-snug text-slate-400">
                  {mlEvidence.evidence_note}
                </p>
              )}
            </div>
          </div>

          {/* Human-Review Trigger Details */}
          {(reviewReasons.length > 0 || result.reasonCodes.length > 0) && (
            <div className="rounded-xl border border-[#E5E9F2] bg-[#F8FAFC] p-3.5">
              <p className="mb-1.5 flex items-center gap-1.5 text-[11px] font-semibold text-slate-700">
                <AlertTriangle className="h-3.5 w-3.5 text-amber-500" aria-hidden="true" />
                Review Trigger Details
              </p>
              {reviewReasons.length > 0 ? (
                <ul className="space-y-1.5 text-xs text-slate-700">
                  {reviewReasons.map((reason, idx) => (
                    <li key={`${reason.code}-${idx}`} className="flex items-start gap-2">
                      <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[#0041A8]" />
                      <span className="min-w-0 break-words">
                        <strong className="font-mono text-[11px] text-slate-800">
                          {reason.code}
                        </strong>
                        {': '}
                        {reason.detail}
                      </span>
                    </li>
                  ))}
                </ul>
              ) : (
                <div className="flex flex-wrap gap-1.5">
                  {result.reasonCodes.map((code) => (
                    <span
                      key={code}
                      className="rounded border border-slate-200 bg-white px-2 py-0.5 font-mono text-[10.5px] text-slate-600"
                    >
                      {code}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      ) : (
        <div className="rounded-xl border border-amber-200 bg-amber-50/70 p-3.5 text-xs text-amber-900">
          <p className="font-semibold">No Explainability Breakdown Returned</p>
          <p className="mt-0.5 text-[11.5px] text-amber-800">
            {result.isMock
              ? 'Mock demo mode returns a minimal preview without live TF-IDF/rule explainability or probability-backed top-3 alternatives. Switch to Live FastAPI Mode to inspect actual backend explanations.'
              : 'The response did not include an explanation object.'}
          </p>
          {result.reasonCodes.length > 0 && (
            <p className="mt-1.5 break-words font-mono text-[10.5px] text-amber-800">
              Reason codes: {result.reasonCodes.join(', ')}
            </p>
          )}
        </div>
      )}

      {/* Policy & Data Classification Footer */}
      <div className="border-t border-slate-100 pt-3 text-[11px] leading-relaxed text-slate-500">
        {result.policyNote && <p>{result.policyNote}</p>}
        <p className="mt-1 text-slate-400">
          Data classification:{' '}
          <span className="font-mono">{result.dataClassification || 'unspecified'}</span>
          {' · '}Not persisted or dispatched.
        </p>
      </div>
    </section>
  );
}
