/**
 * Pure validation, explainability normalization, and error-mapping helpers for
 * CivicAI's complaint classification workflow (`POST /complaints/classify`).
 *
 * Mirrors `api/schemas.py` (`ClassifyComplaintRequest` / `ClassifyComplaintResponse`)
 * and `routing/explainability.py`. Never fabricates scores, explanations, or
 * arbitrary frontend confidence thresholds, and never falls back to mock data in live mode.
 */
import { ApiError, API_BASE_URL, toApiError } from '../services/api.js';
import { classifyComplaint } from '../services/complaintService.js';

export const SOURCE_CHANNELS = Object.freeze(['Portal', 'Phone', 'In-person', 'Other']);

export const DEFAULT_CLASSIFY_THRESHOLDS = Object.freeze({
  threshold: 0.55,
  marginThreshold: 0.1,
});

export const MAX_COMPLAINT_LENGTH = 5000;
export const MAX_SOURCE_CHANNEL_LENGTH = 64;
export const MAX_ALTERNATIVES_DISPLAY = 3;

const LOW_SCORE_REASON_CODES = Object.freeze([
  'below_review_threshold',
  'top_two_model_scores_close',
]);

const ROUTING_METHOD_LABELS = Object.freeze({
  hybrid_agreed: 'Hybrid (Rule & ML Agreed)',
  ml_with_rule_conflict: 'Hybrid (Rule / ML Conflict)',
  ml_only_no_rule_match: 'ML Only (No Rule Match)',
  rule_only: 'Rule Only',
  rule_only_ambiguous: 'Rule Only (Multiple Rules)',
  rule_only_no_match: 'Rule Only (No Match)',
  empty_input_abstained: 'Abstained (Empty Input)',
});

const AGREEMENT_STATUS_LABELS = Object.freeze({
  agree: 'Rules and ML agree',
  disagree: 'Rules and ML disagree',
  partial_overlap_ambiguous_rules: 'Multiple rules matched (partial overlap)',
  no_rule_match: 'No configured rule matched',
  ml_unavailable: 'ML model unavailable',
  not_applicable: 'Not applicable',
});

function isPlainObject(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function isUnitProbability(value) {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0 && value <= 1;
}

export function formatScorePercent(score, decimals = 1) {
  if (!isUnitProbability(score)) {
    return null;
  }
  return `${(score * 100).toFixed(decimals)}%`;
}

export function formatDepartmentLabel(rawLabel) {
  if (rawLabel === null || rawLabel === undefined || String(rawLabel).trim() === '') {
    return 'Not predicted';
  }
  return String(rawLabel)
    .trim()
    .split('_')
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(' ');
}

export function formatRoutingMethod(rawMethod) {
  if (!rawMethod || typeof rawMethod !== 'string') {
    return null;
  }
  return ROUTING_METHOD_LABELS[rawMethod] || rawMethod;
}

export function formatAgreementStatus(rawStatus) {
  if (!rawStatus || typeof rawStatus !== 'string') {
    return null;
  }
  return AGREEMENT_STATUS_LABELS[rawStatus] || rawStatus;
}

function parseUnitIntervalNumber(value, label) {
  if (value === '' || value === null || value === undefined) {
    return { ok: false, error: `${label} is required and must be between 0.0 and 1.0.` };
  }
  const num = Number(value);
  if (!Number.isFinite(num) || num < 0 || num > 1) {
    return { ok: false, error: `${label} must be a number between 0.0 and 1.0.` };
  }
  return { ok: true, value: num };
}

/**
 * Client-side form validation mirroring Pydantic `ClassifyComplaintRequest`.
 */
export function validateClassificationForm({
  complaintText = '',
  threshold = DEFAULT_CLASSIFY_THRESHOLDS.threshold,
  marginThreshold = DEFAULT_CLASSIFY_THRESHOLDS.marginThreshold,
  sourceChannel = '',
} = {}) {
  const errors = {};
  const text = String(complaintText ?? '');

  if (!text.trim()) {
    errors.complaintText = 'Enter complaint text before requesting classification.';
  } else if (text.length > MAX_COMPLAINT_LENGTH) {
    errors.complaintText = `Complaint text must be ${MAX_COMPLAINT_LENGTH} characters or fewer (currently ${text.length}).`;
  }

  const parsedThreshold = parseUnitIntervalNumber(threshold, 'Score threshold');
  if (!parsedThreshold.ok) {
    errors.threshold = parsedThreshold.error;
  }

  const parsedMargin = parseUnitIntervalNumber(marginThreshold, 'Margin threshold');
  if (!parsedMargin.ok) {
    errors.marginThreshold = parsedMargin.error;
  }

  const channel = String(sourceChannel ?? '').trim();
  if (channel.length > MAX_SOURCE_CHANNEL_LENGTH) {
    errors.sourceChannel = `Source channel must be ${MAX_SOURCE_CHANNEL_LENGTH} characters or fewer.`;
  }

  const valid = Object.keys(errors).length === 0;
  return {
    valid,
    errors,
    payload: valid
      ? {
          complaintText: text,
          threshold: parsedThreshold.value,
          marginThreshold: parsedMargin.value,
          sourceChannel: channel || undefined,
        }
      : null,
  };
}

/**
 * Strict runtime validation of `POST /complaints/classify` response payloads
 * against `api/schemas.py` (`ClassifyComplaintResponse`).
 */
export function validateClassificationResponse(response, { requestedMock = false } = {}) {
  const errors = [];
  const pushError = (loc, msg) => errors.push({ loc, msg });

  if (!isPlainObject(response)) {
    pushError(['response'], 'Expected a JSON object classification response.');
    return { valid: false, errors, isMock: false };
  }

  const isMock = response.source === 'mock';
  if (!requestedMock && isMock) {
    pushError(['source'], 'Mock response received while Live API Mode was requested.');
    return { valid: false, errors, isMock: true };
  }

  if (
    response.suggested_label !== undefined &&
    response.suggested_label !== null &&
    typeof response.suggested_label !== 'string'
  ) {
    pushError(['suggested_label'], 'Expected a string or null.');
  }

  if (
    response.second_label !== undefined &&
    response.second_label !== null &&
    typeof response.second_label !== 'string'
  ) {
    pushError(['second_label'], 'Expected a string or null.');
  }

  if (
    response.score !== undefined &&
    response.score !== null &&
    !isUnitProbability(response.score)
  ) {
    pushError(['score'], 'Expected a finite number between 0 and 1, or null.');
  }

  if (
    response.second_score !== undefined &&
    response.second_score !== null &&
    !isUnitProbability(response.second_score)
  ) {
    pushError(['second_score'], 'Expected a finite number between 0 and 1, or null.');
  }

  if (!isMock && typeof response.score_is_calibrated !== 'boolean') {
    pushError(['score_is_calibrated'], 'Live responses must include boolean score_is_calibrated.');
  } else if (
    response.score_is_calibrated !== undefined &&
    typeof response.score_is_calibrated !== 'boolean'
  ) {
    pushError(['score_is_calibrated'], 'Expected a boolean.');
  }

  if (typeof response.review_required !== 'boolean') {
    pushError(['review_required'], 'Expected a boolean review_required flag.');
  }

  if (response.reason_codes !== undefined) {
    if (
      !Array.isArray(response.reason_codes) ||
      !response.reason_codes.every((code) => typeof code === 'string')
    ) {
      pushError(['reason_codes'], 'Expected an array of string reason codes.');
    }
  }

  if (response.rule_candidates !== undefined && response.rule_candidates !== null) {
    if (!isPlainObject(response.rule_candidates)) {
      pushError(['rule_candidates'], 'Expected an object mapping rule names to phrase arrays.');
    } else {
      Object.entries(response.rule_candidates).forEach(([key, phrases]) => {
        if (!Array.isArray(phrases) || !phrases.every((p) => typeof p === 'string')) {
          pushError(['rule_candidates', key], 'Expected an array of matched phrase strings.');
        }
      });
    }
  }

  if (response.alternatives !== undefined && response.alternatives !== null) {
    if (!Array.isArray(response.alternatives)) {
      pushError(['alternatives'], 'Expected an array of alternative predictions.');
    } else {
      response.alternatives.forEach((item, idx) => {
        if (
          !isPlainObject(item) ||
          typeof item.label !== 'string' ||
          !item.label.trim() ||
          !isUnitProbability(item.score)
        ) {
          pushError(
            ['alternatives', idx],
            'Each alternative must have a non-empty string label and a numeric score in [0, 1].'
          );
        }
      });
    }
  }

  if (response.explanation !== undefined && response.explanation !== null) {
    if (!isPlainObject(response.explanation)) {
      pushError(['explanation'], 'Expected an explanation object or null.');
    } else {
      const exp = response.explanation;
      if (
        exp.routing_method !== undefined &&
        exp.routing_method !== null &&
        typeof exp.routing_method !== 'string'
      ) {
        pushError(['explanation', 'routing_method'], 'Expected a string or null.');
      }

      if (exp.rule_evidence !== undefined && exp.rule_evidence !== null) {
        if (
          !isPlainObject(exp.rule_evidence) ||
          (exp.rule_evidence.matched_rules !== undefined &&
            !Array.isArray(exp.rule_evidence.matched_rules))
        ) {
          pushError(['explanation', 'rule_evidence'], 'Expected rule_evidence object with matched_rules array.');
        }
      }

      if (exp.ml_evidence !== undefined && exp.ml_evidence !== null) {
        if (!isPlainObject(exp.ml_evidence)) {
          pushError(['explanation', 'ml_evidence'], 'Expected an ml_evidence object.');
        } else {
          const ml = exp.ml_evidence;
          if (ml.available !== undefined && typeof ml.available !== 'boolean') {
            pushError(['explanation', 'ml_evidence', 'available'], 'Expected a boolean.');
          }
          if (ml.score !== undefined && ml.score !== null && !isUnitProbability(ml.score)) {
            pushError(['explanation', 'ml_evidence', 'score'], 'Expected a score in [0, 1] or null.');
          }
          if (
            ml.score_is_calibrated !== undefined &&
            typeof ml.score_is_calibrated !== 'boolean'
          ) {
            pushError(['explanation', 'ml_evidence', 'score_is_calibrated'], 'Expected a boolean.');
          }
          if (
            ml.score_margin !== undefined &&
            ml.score_margin !== null &&
            !isUnitProbability(ml.score_margin)
          ) {
            pushError(
              ['explanation', 'ml_evidence', 'score_margin'],
              'Expected a finite margin in [0, 1] or null.'
            );
          }
          if (ml.top_feature_contributions !== undefined) {
            if (!Array.isArray(ml.top_feature_contributions)) {
              pushError(
                ['explanation', 'ml_evidence', 'top_feature_contributions'],
                'Expected an array of feature contributions.'
              );
            } else {
              ml.top_feature_contributions.forEach((fc, idx) => {
                if (
                  !isPlainObject(fc) ||
                  typeof fc.feature !== 'string' ||
                  typeof fc.contribution !== 'number' ||
                  !Number.isFinite(fc.contribution)
                ) {
                  pushError(
                    ['explanation', 'ml_evidence', 'top_feature_contributions', idx],
                    'Each feature contribution requires a string feature and finite numeric contribution.'
                  );
                }
              });
            }
          }
        }
      }

      if (exp.human_review !== undefined && exp.human_review !== null) {
        if (!isPlainObject(exp.human_review)) {
          pushError(['explanation', 'human_review'], 'Expected a human_review object.');
        } else {
          if (
            exp.human_review.required !== undefined &&
            typeof exp.human_review.required !== 'boolean'
          ) {
            pushError(['explanation', 'human_review', 'required'], 'Expected a boolean.');
          } else if (
            typeof exp.human_review.required === 'boolean' &&
            typeof response.review_required === 'boolean' &&
            exp.human_review.required !== response.review_required
          ) {
            pushError(
              ['explanation', 'human_review', 'required'],
              'human_review.required does not match top-level review_required.'
            );
          }

          if (exp.human_review.reasons !== undefined) {
            if (
              !Array.isArray(exp.human_review.reasons) ||
              !exp.human_review.reasons.every(
                (r) =>
                  isPlainObject(r) &&
                  typeof r.code === 'string' &&
                  typeof r.detail === 'string'
              )
            ) {
              pushError(
                ['explanation', 'human_review', 'reasons'],
                'Expected an array of { code, detail } review reason objects.'
              );
            }
          }
        }
      }
    }
  }

  return { valid: errors.length === 0, errors, isMock };
}

/**
 * Extract up to top 3 probability-backed predictions strictly from model output.
 * Returns an empty array when probability output is unavailable or in mock mode.
 */
export function getTopAlternativePredictions(result, maxItems = MAX_ALTERNATIVES_DISPLAY) {
  if (!result || result.isMock) {
    return [];
  }
  if (result.explanation?.mlEvidence?.available === false) {
    return [];
  }
  if (!Array.isArray(result.alternatives) || result.alternatives.length === 0) {
    return [];
  }
  const scored = result.alternatives.filter(
    (item) => item && typeof item.label === 'string' && isUnitProbability(item.score)
  );
  if (scored.length === 0) {
    return [];
  }
  return scored.slice(0, maxItems).map((item, idx) => ({
    rank: idx + 1,
    isTopPrediction: idx === 0,
    label: item.label,
    displayLabel: item.displayLabel || formatDepartmentLabel(item.label),
    score: item.score,
    scorePercent: formatScorePercent(item.score),
  }));
}

/**
 * Derive low-score warning signals purely from backend-emitted review reason codes.
 * Does not apply any arbitrary frontend threshold.
 */
export function getLowScoreSignals(result) {
  const codes = new Set(Array.isArray(result?.reasonCodes) ? result.reasonCodes : []);
  const structuredReasons = Array.isArray(result?.explanation?.humanReview?.reasons)
    ? result.explanation.humanReview.reasons
    : [];

  structuredReasons.forEach((item) => {
    if (item && typeof item.code === 'string') {
      codes.add(item.code);
    }
  });

  const isBelowThreshold = codes.has('below_review_threshold');
  const isCloseMargin = codes.has('top_two_model_scores_close');
  const matchedReasons = structuredReasons.filter((item) =>
    LOW_SCORE_REASON_CODES.includes(item.code)
  );

  return {
    isLowScore: isBelowThreshold || isCloseMargin,
    isBelowThreshold,
    isCloseMargin,
    reasons: matchedReasons,
  };
}

/**
 * Validate and normalize a `ClassifyComplaintResponse` (or explicit mock response)
 * using only fields actually returned by the payload.
 */
export function normalizeClassificationResult(response, { requestedMock = false } = {}) {
  const validation = validateClassificationResponse(response, { requestedMock });
  if (!validation.valid) {
    if (!requestedMock && validation.isMock) {
      throw new ApiError(
        'Received a mock response while Live API Mode was selected. No fake result was displayed.',
        { errorCode: 'unexpected_mock_response', details: validation.errors }
      );
    }
    throw new ApiError(
      'Received a malformed classification response that failed schema validation.',
      { errorCode: 'invalid_response', details: validation.errors }
    );
  }

  const isMock = validation.isMock;
  const rawExplanation =
    response.explanation && typeof response.explanation === 'object'
      ? response.explanation
      : null;

  const suggestedLabel =
    response.suggested_label ?? rawExplanation?.predicted_department ?? null;
  const routingMethodRaw = rawExplanation?.routing_method ?? null;

  const alternatives = Array.isArray(response.alternatives)
    ? response.alternatives.map((item) => ({
        label: item.label,
        displayLabel: formatDepartmentLabel(item.label),
        score: item.score,
        scorePercent: formatScorePercent(item.score),
      }))
    : null;

  const ruleCandidates = isPlainObject(response.rule_candidates)
    ? response.rule_candidates
    : null;

  const explanation = rawExplanation
    ? {
        schemaVersion: rawExplanation.schema_version ?? null,
        appVersion: rawExplanation.app_version ?? null,
        predictedDepartment: rawExplanation.predicted_department ?? null,
        routingMethod: rawExplanation.routing_method ?? null,
        ruleEvidence: rawExplanation.rule_evidence || null,
        mlEvidence: rawExplanation.ml_evidence || null,
        ruleMlAgreement: rawExplanation.rule_ml_agreement || null,
        humanReview: rawExplanation.human_review || null,
        summary: typeof rawExplanation.summary === 'string' ? rawExplanation.summary : '',
        policyNote: rawExplanation.policy_note || null,
        evidenceNature: rawExplanation.evidence_nature || null,
      }
    : null;

  const score = isUnitProbability(response.score) ? response.score : null;
  const secondScore = isUnitProbability(response.second_score) ? response.second_score : null;

  const normalized = {
    isMock,
    persisted: false,
    appVersion: response.app_version ?? null,
    modelVersion: response.model_version ?? null,
    dataClassification: response.data_classification ?? null,
    sourceChannel: response.source_channel ?? null,
    suggestedLabel,
    predictedDepartmentDisplay: formatDepartmentLabel(suggestedLabel),
    routingMethodRaw,
    routingMethodDisplay: formatRoutingMethod(routingMethodRaw),
    score,
    scorePercent: formatScorePercent(score),
    scoreIsCalibrated:
      typeof response.score_is_calibrated === 'boolean'
        ? response.score_is_calibrated
        : null,
    secondLabel: response.second_label ?? null,
    secondLabelDisplay: response.second_label ? formatDepartmentLabel(response.second_label) : null,
    secondScore,
    secondScorePercent: formatScorePercent(secondScore),
    reviewRequired: response.review_required,
    reasonCodes: Array.isArray(response.reason_codes) ? response.reason_codes : [],
    ruleCandidates,
    alternatives,
    policyNote: response.policy_note ?? rawExplanation?.policy_note ?? null,
    explanation,
  };

  const topAlternatives = getTopAlternativePredictions(normalized);
  const lowScoreSignals = getLowScoreSignals(normalized);

  return {
    ...normalized,
    topAlternatives,
    hasProbabilityOutput: topAlternatives.length > 0,
    lowScoreSignals,
  };
}

/**
 * Convert a caught API / validation / network / timeout error into a structured UI error object.
 */
export function classifyErrorDetails(error) {
  const apiErr = toApiError(error);

  if (apiErr.errorCode === 'invalid_response' || apiErr.errorCode === 'unexpected_mock_response') {
    return {
      kind: 'invalid_response',
      title:
        apiErr.errorCode === 'unexpected_mock_response'
          ? 'Unexpected Mock Response'
          : 'Invalid API Response',
      message: apiErr.message,
      errorCode: apiErr.errorCode,
      status: apiErr.status,
      details: apiErr.details,
      canRetry: true,
    };
  }

  if (apiErr.isTimeout) {
    return {
      kind: 'timeout',
      title: 'Request Timed Out',
      message: `${apiErr.message} Verify the FastAPI server is responsive and retry.`,
      errorCode: apiErr.errorCode,
      status: apiErr.status,
      details: apiErr.details,
      canRetry: true,
    };
  }

  if (apiErr.isNetworkError) {
    return {
      kind: 'network',
      title: 'Backend Unreachable',
      message:
        'Unable to reach the FastAPI classification endpoint. Confirm the server is running and CORS allows this origin. No fallback mock prediction was returned.',
      errorCode: apiErr.errorCode,
      status: apiErr.status,
      details: null,
      canRetry: true,
    };
  }

  if (apiErr.errorCode === 'aborted') {
    return {
      kind: 'aborted',
      title: 'Request Cancelled',
      message: apiErr.message,
      errorCode: apiErr.errorCode,
      status: apiErr.status,
      details: null,
      canRetry: true,
    };
  }

  if (apiErr.status === 422) {
    return {
      kind: 'validation',
      title: 'Request Validation Failed (422)',
      message: apiErr.message,
      errorCode: apiErr.errorCode,
      status: 422,
      details: apiErr.details,
      canRetry: false,
    };
  }

  if (apiErr.status === 503) {
    return {
      kind: 'unavailable',
      title: 'Routing Model Unavailable (503)',
      message: apiErr.message,
      errorCode: apiErr.errorCode,
      status: 503,
      details: null,
      canRetry: true,
    };
  }

  if (apiErr.status !== null && apiErr.status >= 500) {
    return {
      kind: 'server',
      title: `Server Error (${apiErr.status})`,
      message: apiErr.message,
      errorCode: apiErr.errorCode,
      status: apiErr.status,
      details: null,
      canRetry: true,
    };
  }

  return {
    kind: 'error',
    title: 'Classification Failed',
    message: apiErr.message,
    errorCode: apiErr.errorCode,
    status: apiErr.status,
    details: apiErr.details,
    canRetry: true,
  };
}

/**
 * Execute validation + `classifyComplaint()` + response validation/normalization.
 * Reusable in automated Node integration tests and matches the UI flow exactly.
 */
export async function runComplaintClassification({
  formValues,
  useMock = false,
  baseUrl = API_BASE_URL,
  timeoutMs = 15000,
  classifyFn = classifyComplaint,
  fetchImpl = undefined,
} = {}) {
  const validation = validateClassificationForm(formValues);
  if (!validation.valid) {
    return {
      ok: false,
      stage: 'validation',
      errors: validation.errors,
      result: null,
      error: null,
    };
  }

  const options = {
    useMock: Boolean(useMock),
    baseUrl,
    timeoutMs,
  };
  if (fetchImpl !== undefined) {
    options.fetchImpl = fetchImpl;
  }

  try {
    const raw = await classifyFn(validation.payload, options);
    const normalized = normalizeClassificationResult(raw, {
      requestedMock: Boolean(useMock),
    });
    return {
      ok: true,
      stage: 'success',
      errors: {},
      result: normalized,
      error: null,
    };
  } catch (err) {
    return {
      ok: false,
      stage: 'api',
      errors: {},
      result: null,
      error: classifyErrorDetails(err),
    };
  }
}
