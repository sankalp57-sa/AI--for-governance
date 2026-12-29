/**
 * Pure validation, response normalization, and error-mapping helpers for the
 * CivicAI complaint classification workflow (`POST /complaints/classify`).
 *
 * Uses only fields defined by `api/schemas.py` (`ClassifyComplaintResponse`).
 * Never fabricates missing explainability data or falls back to mock data in live mode.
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
 * Normalize a `ClassifyComplaintResponse` (or explicit mock-mode response) using
 * only fields present in the returned payload. Rejects mock payloads in live mode.
 */
export function normalizeClassificationResult(response, { requestedMock = false } = {}) {
  if (!response || typeof response !== 'object') {
    throw new ApiError('Received an invalid classification response from the server.', {
      errorCode: 'invalid_response',
    });
  }

  const isMock = response.source === 'mock';
  if (!requestedMock && isMock) {
    throw new ApiError(
      'Received a mock response while Live API Mode was selected. No fake result was displayed.',
      { errorCode: 'unexpected_mock_response' }
    );
  }

  const rawExplanation =
    response.explanation && typeof response.explanation === 'object'
      ? response.explanation
      : null;

  const suggestedLabel =
    response.suggested_label ?? rawExplanation?.predicted_department ?? null;
  const routingMethodRaw = rawExplanation?.routing_method ?? null;

  const alternatives = Array.isArray(response.alternatives)
    ? response.alternatives
        .filter((item) => item && typeof item === 'object' && item.label !== undefined)
        .map((item) => ({
          label: String(item.label),
          displayLabel: formatDepartmentLabel(item.label),
          score: typeof item.score === 'number' && Number.isFinite(item.score) ? item.score : null,
        }))
    : null;

  const ruleCandidates =
    response.rule_candidates &&
    typeof response.rule_candidates === 'object' &&
    !Array.isArray(response.rule_candidates)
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
        summary: rawExplanation.summary || '',
        policyNote: rawExplanation.policy_note || null,
        evidenceNature: rawExplanation.evidence_nature || null,
      }
    : null;

  return {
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
    score:
      typeof response.score === 'number' && Number.isFinite(response.score)
        ? response.score
        : null,
    scoreIsCalibrated:
      typeof response.score_is_calibrated === 'boolean'
        ? response.score_is_calibrated
        : null,
    secondLabel: response.second_label ?? null,
    secondLabelDisplay: response.second_label ? formatDepartmentLabel(response.second_label) : null,
    secondScore:
      typeof response.second_score === 'number' && Number.isFinite(response.second_score)
        ? response.second_score
        : null,
    reviewRequired: Boolean(response.review_required),
    reasonCodes: Array.isArray(response.reason_codes) ? response.reason_codes : [],
    ruleCandidates,
    alternatives,
    policyNote: response.policy_note ?? rawExplanation?.policy_note ?? null,
    explanation,
  };
}

/**
 * Convert a caught API / network / timeout error into a structured UI error object.
 */
export function classifyErrorDetails(error) {
  const apiErr = toApiError(error);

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
 * Execute validation + `classifyComplaint()` + response/error normalization.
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
