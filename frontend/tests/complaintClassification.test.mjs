import test from 'node:test';
import assert from 'node:assert/strict';
import {
  classifyErrorDetails,
  formatAgreementStatus,
  formatDepartmentLabel,
  formatRoutingMethod,
  formatScorePercent,
  getLowScoreSignals,
  getTopAlternativePredictions,
  normalizeClassificationResult,
  runComplaintClassification,
  validateClassificationForm,
  validateClassificationResponse,
} from '../src/utils/complaintClassification.js';
import { ApiError } from '../src/services/api.js';

function jsonResponse(body, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: { get: (k) => (k.toLowerCase() === 'content-type' ? 'application/json' : null) },
    json: async () => body,
  };
}

const SAMPLE_FASTAPI_RESPONSE = {
  app_version: 'v0.9-dev',
  model_version: 'v0.9-dev-hybrid-tfidf-logreg',
  data_classification: 'synthetic_demo',
  source_channel: 'Phone',
  suggested_label: 'water_supply',
  score: 0.241,
  score_is_calibrated: false,
  second_label: 'drainage',
  second_score: 0.192,
  review_required: true,
  reason_codes: ['below_review_threshold', 'top_two_model_scores_close'],
  rule_candidates: { water_supply: ['no water', 'water supply'] },
  alternatives: [
    { label: 'water_supply', score: 0.241 },
    { label: 'drainage', score: 0.192 },
    { label: 'sanitation', score: 0.151 },
    { label: 'roads', score: 0.12 },
  ],
  policy_note: 'Recommendation only. A staff member must confirm the final department.',
  explanation: {
    schema_version: '1.0',
    app_version: 'v0.9-dev',
    predicted_department: 'water_supply',
    routing_method: 'hybrid_agreed',
    rule_evidence: {
      matched: true,
      candidate_count: 1,
      matched_rules: [{ rule_name: 'water_supply', matched_phrases: ['no water', 'water supply'] }],
      vague_phrases_matched: [],
    },
    ml_evidence: {
      available: true,
      predicted_department: 'water_supply',
      score: 0.241,
      score_is_calibrated: false,
      second_department: 'drainage',
      second_score: 0.192,
      score_margin: 0.049,
      alternatives: [
        { label: 'water_supply', score: 0.241 },
        { label: 'drainage', score: 0.192 },
        { label: 'sanitation', score: 0.151 },
      ],
      top_feature_contributions: [
        {
          feature: 'water',
          tfidf_weight: 0.62,
          model_coefficient: 0.85,
          contribution: 0.527,
          direction: 'supports_predicted_department',
        },
      ],
      evidence_note: 'Linear TF-IDF x Logistic Regression log-odds contributions (not causal proof).',
    },
    rule_ml_agreement: {
      status: 'agree',
      agree: true,
      rule_departments: ['water_supply'],
      ml_department: 'water_supply',
      detail: "Rule evidence and ML prediction agree on 'water_supply'.",
    },
    human_review: {
      required: true,
      reason_codes: ['below_review_threshold', 'top_two_model_scores_close'],
      reasons: [
        {
          code: 'below_review_threshold',
          condition: 'top_score < 0.55',
          detail: 'Top uncalibrated ML score (0.241) is below review threshold (0.55).',
        },
        {
          code: 'top_two_model_scores_close',
          condition: 'score_margin < 0.10',
          detail: 'Top-two class score margin (0.049) is below margin threshold (0.10).',
        },
      ],
    },
    summary: 'Hybrid rules and ML agree on water_supply; human review requested.',
    policy_note: 'Recommendation only.',
    evidence_nature: 'model_and_rule_evidence_not_causal',
  },
};

test('validateClassificationForm enforces FastAPI request bounds', () => {
  const blank = validateClassificationForm({ complaintText: '   \n\t ' });
  assert.equal(blank.valid, false);
  assert.ok(blank.errors.complaintText);

  const tooLong = validateClassificationForm({ complaintText: 'a'.repeat(5001) });
  assert.equal(tooLong.valid, false);
  assert.match(tooLong.errors.complaintText, /5000/);

  const badThresholds = validateClassificationForm({
    complaintText: 'No water supply',
    threshold: '1.2',
    marginThreshold: '-0.1',
  });
  assert.equal(badThresholds.valid, false);
  assert.ok(badThresholds.errors.threshold);
  assert.ok(badThresholds.errors.marginThreshold);

  const valid = validateClassificationForm({
    complaintText: 'There is no water supply today',
    threshold: '0.55',
    marginThreshold: '0.10',
    sourceChannel: '',
  });
  assert.equal(valid.valid, true);
  assert.deepEqual(valid.payload, {
    complaintText: 'There is no water supply today',
    threshold: 0.55,
    marginThreshold: 0.1,
    sourceChannel: undefined,
  });
});

test('validateClassificationResponse rejects malformed API payloads', () => {
  assert.equal(validateClassificationResponse(null).valid, false);
  assert.equal(validateClassificationResponse([]).valid, false);

  const missingReviewFlag = { ...SAMPLE_FASTAPI_RESPONSE };
  delete missingReviewFlag.review_required;
  assert.equal(validateClassificationResponse(missingReviewFlag).valid, false);

  const outOfRangeScore = { ...SAMPLE_FASTAPI_RESPONSE, score: 1.4 };
  assert.equal(validateClassificationResponse(outOfRangeScore).valid, false);

  const stringScore = { ...SAMPLE_FASTAPI_RESPONSE, score: '0.241' };
  assert.equal(validateClassificationResponse(stringScore).valid, false);

  const missingCalibrated = { ...SAMPLE_FASTAPI_RESPONSE };
  delete missingCalibrated.score_is_calibrated;
  assert.equal(validateClassificationResponse(missingCalibrated).valid, false);

  const badAlternative = {
    ...SAMPLE_FASTAPI_RESPONSE,
    alternatives: [{ label: 'water_supply', score: 2.0 }],
  };
  assert.equal(validateClassificationResponse(badAlternative).valid, false);

  const badRuleCandidates = {
    ...SAMPLE_FASTAPI_RESPONSE,
    rule_candidates: { water_supply: 'not-an-array' },
  };
  assert.equal(validateClassificationResponse(badRuleCandidates).valid, false);

  const mismatchedReview = {
    ...SAMPLE_FASTAPI_RESPONSE,
    review_required: true,
    explanation: {
      ...SAMPLE_FASTAPI_RESPONSE.explanation,
      human_review: {
        ...SAMPLE_FASTAPI_RESPONSE.explanation.human_review,
        required: false,
      },
    },
  };
  assert.equal(validateClassificationResponse(mismatchedReview).valid, false);
});

test('runComplaintClassification integrates live classifyComplaint() with percentages and top 3 predictions', async () => {
  let captured = null;
  const fetchImpl = async (url, init) => {
    captured = { url, method: init.method, headers: init.headers, body: JSON.parse(init.body) };
    return jsonResponse(SAMPLE_FASTAPI_RESPONSE);
  };

  const outcome = await runComplaintClassification({
    formValues: {
      complaintText: 'There is no water supply today',
      threshold: '0.55',
      marginThreshold: '0.10',
      sourceChannel: 'Phone',
    },
    useMock: false,
    baseUrl: 'http://127.0.0.1:8000',
    fetchImpl,
  });

  assert.equal(outcome.ok, true);
  assert.equal(outcome.stage, 'success');
  assert.equal(captured.url, 'http://127.0.0.1:8000/complaints/classify');
  assert.equal(captured.method, 'POST');
  assert.equal(captured.headers['Content-Type'], 'application/json');
  assert.deepEqual(captured.body, {
    complaint_text: 'There is no water supply today',
    threshold: 0.55,
    margin_threshold: 0.1,
    source_channel: 'Phone',
  });

  const { result } = outcome;
  assert.equal(result.isMock, false);
  assert.equal(result.persisted, false);
  assert.equal(result.suggestedLabel, 'water_supply');
  assert.equal(result.predictedDepartmentDisplay, 'Water Supply');
  assert.equal(result.routingMethodRaw, 'hybrid_agreed');
  assert.equal(result.routingMethodDisplay, 'Hybrid (Rule & ML Agreed)');
  assert.equal(result.score, 0.241);
  assert.equal(result.scorePercent, '24.1%');
  assert.equal(result.scoreIsCalibrated, false);
  assert.equal(result.reviewRequired, true);
  assert.equal(result.hasProbabilityOutput, true);
  assert.equal(result.topAlternatives.length, 3);
  assert.equal(result.topAlternatives[0].rank, 1);
  assert.equal(result.topAlternatives[0].isTopPrediction, true);
  assert.equal(result.topAlternatives[0].scorePercent, '24.1%');
  assert.equal(result.topAlternatives[2].displayLabel, 'Sanitation');
  assert.equal(result.lowScoreSignals.isLowScore, true);
  assert.equal(result.lowScoreSignals.isBelowThreshold, true);
  assert.equal(result.lowScoreSignals.isCloseMargin, true);
  assert.equal(result.lowScoreSignals.reasons.length, 2);
  assert.equal(result.explanation.mlEvidence.top_feature_contributions[0].feature, 'water');
  assert.equal(result.explanation.ruleMlAgreement.agree, true);
});

test('getTopAlternativePredictions and getLowScoreSignals avoid fabricated data and arbitrary thresholds', () => {
  const noProb = {
    isMock: false,
    explanation: { mlEvidence: { available: false } },
    alternatives: [{ label: 'roads', displayLabel: 'Roads', score: 0.4 }],
  };
  assert.deepEqual(getTopAlternativePredictions(noProb), []);

  const mockWithAlts = {
    isMock: true,
    alternatives: [{ label: 'roads', displayLabel: 'Roads', score: 0.4 }],
  };
  assert.deepEqual(getTopAlternativePredictions(mockWithAlts), []);

  // Even a score of 0.35 must not trigger a low-score warning without backend reason codes.
  const noBackendLowScoreFlag = getLowScoreSignals({
    score: 0.35,
    reasonCodes: ['no_extra_review_triggered_by_demo_policy'],
    explanation: { humanReview: { reasons: [] } },
  });
  assert.equal(noBackendLowScoreFlag.isLowScore, false);
  assert.equal(noBackendLowScoreFlag.isBelowThreshold, false);
  assert.equal(noBackendLowScoreFlag.isCloseMargin, false);
});

test('mock mode stays explicit and never fabricates explainability or calls fetch', async () => {
  let fetchCalled = false;
  const fetchImpl = async () => {
    fetchCalled = true;
    return jsonResponse(SAMPLE_FASTAPI_RESPONSE);
  };

  const outcome = await runComplaintClassification({
    formValues: {
      complaintText: 'There is no water supply today',
      threshold: '0.55',
      marginThreshold: '0.10',
      sourceChannel: 'Portal',
    },
    useMock: true,
    fetchImpl,
  });

  assert.equal(fetchCalled, false);
  assert.equal(outcome.ok, true);
  assert.equal(outcome.result.isMock, true);
  assert.equal(outcome.result.persisted, false);
  assert.equal(outcome.result.explanation, null);
  assert.equal(outcome.result.hasProbabilityOutput, false);
  assert.deepEqual(outcome.result.topAlternatives, []);
  assert.equal(outcome.result.routingMethodDisplay, null);
  assert.equal(outcome.result.scoreIsCalibrated, false);
});

test('live mode rejects mock or malformed responses and handles network/HTTP errors without fallback', async () => {
  assert.throws(
    () => normalizeClassificationResult({ source: 'mock', suggested_label: 'roads' }, { requestedMock: false }),
    (err) => err instanceof ApiError && err.errorCode === 'unexpected_mock_response'
  );

  const malformedOutcome = await runComplaintClassification({
    formValues: { complaintText: 'No water supply', threshold: 0.55, marginThreshold: 0.1 },
    useMock: false,
    fetchImpl: async () => jsonResponse({ suggested_label: 'water_supply', score: 9.5 }),
  });
  assert.equal(malformedOutcome.ok, false);
  assert.equal(malformedOutcome.stage, 'api');
  assert.equal(malformedOutcome.error.kind, 'invalid_response');
  assert.ok(malformedOutcome.error.details.length >= 1);

  const networkOutcome = await runComplaintClassification({
    formValues: { complaintText: 'No water supply', threshold: 0.55, marginThreshold: 0.1 },
    useMock: false,
    fetchImpl: async () => {
      throw new TypeError('Failed to fetch');
    },
  });
  assert.equal(networkOutcome.ok, false);
  assert.equal(networkOutcome.stage, 'api');
  assert.equal(networkOutcome.error.kind, 'network');
  assert.equal(networkOutcome.error.canRetry, true);

  const timeoutOutcome = await runComplaintClassification({
    formValues: { complaintText: 'No water supply', threshold: 0.55, marginThreshold: 0.1 },
    useMock: false,
    timeoutMs: 20,
    fetchImpl: (_url, { signal }) =>
      new Promise((_resolve, reject) => {
        signal.addEventListener('abort', () => {
          const e = new Error('aborted');
          e.name = 'AbortError';
          reject(e);
        });
      }),
  });
  assert.equal(timeoutOutcome.ok, false);
  assert.equal(timeoutOutcome.error.kind, 'timeout');
  assert.equal(timeoutOutcome.error.canRetry, true);

  const validation422 = await runComplaintClassification({
    formValues: { complaintText: 'No water supply', threshold: 0.55, marginThreshold: 0.1 },
    useMock: false,
    fetchImpl: async () =>
      jsonResponse(
        {
          error_code: 'validation_error',
          message: 'Invalid request payload.',
          details: [{ loc: ['body', 'complaint_text'], msg: 'Invalid input' }],
        },
        422
      ),
  });
  assert.equal(validation422.ok, false);
  assert.equal(validation422.error.kind, 'validation');
  assert.equal(validation422.error.status, 422);
  assert.equal(validation422.error.canRetry, false);

  const unavailable503 = await runComplaintClassification({
    formValues: { complaintText: 'No water supply', threshold: 0.55, marginThreshold: 0.1 },
    useMock: false,
    fetchImpl: async () =>
      jsonResponse(
        { error_code: 'model_unavailable', message: 'Routing model is not currently available.' },
        503
      ),
  });
  assert.equal(unavailable503.ok, false);
  assert.equal(unavailable503.error.kind, 'unavailable');
  assert.equal(unavailable503.error.canRetry, true);
});

test('runComplaintClassification stops at local validation before calling classifyFn', async () => {
  let called = false;
  const outcome = await runComplaintClassification({
    formValues: { complaintText: '   ', threshold: 0.55, marginThreshold: 0.1 },
    useMock: false,
    classifyFn: async () => {
      called = true;
      return SAMPLE_FASTAPI_RESPONSE;
    },
  });

  assert.equal(called, false);
  assert.equal(outcome.ok, false);
  assert.equal(outcome.stage, 'validation');
  assert.ok(outcome.errors.complaintText);
});

test('format helpers and server error mapping handle edge cases safely', () => {
  assert.equal(formatScorePercent(0.241), '24.1%');
  assert.equal(formatScorePercent(0), '0.0%');
  assert.equal(formatScorePercent(1), '100.0%');
  assert.equal(formatScorePercent(1.2), null);
  assert.equal(formatScorePercent(null), null);
  assert.equal(formatDepartmentLabel('street_lighting'), 'Street Lighting');
  assert.equal(formatDepartmentLabel(null), 'Not predicted');
  assert.equal(formatRoutingMethod(null), null);
  assert.equal(formatRoutingMethod('ml_with_rule_conflict'), 'Hybrid (Rule / ML Conflict)');
  assert.equal(formatAgreementStatus('agree'), 'Rules and ML agree');

  const serverErr = classifyErrorDetails(
    new ApiError('Internal error', { status: 500, errorCode: 'internal_error' })
  );
  assert.equal(serverErr.kind, 'server');
  assert.equal(serverErr.canRetry, true);
});
