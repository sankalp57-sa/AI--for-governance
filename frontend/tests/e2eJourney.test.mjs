import test from 'node:test';
import assert from 'node:assert/strict';
import { HEALTH_STATES, executeHealthCheck } from '../src/utils/apiHealth.js';
import { runComplaintClassification } from '../src/utils/complaintClassification.js';

function jsonResponse(body, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: { get: (k) => (k.toLowerCase() === 'content-type' ? 'application/json' : null) },
    json: async () => body,
  };
}

function createDeferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

test('full frontend journey covers loading, live classification, outage, timeout, retry, and recovery', async () => {
  let serverPhase = 'healthy';
  const requests = [];

  const simulatedFetch = async (url, init) => {
    requests.push({ url, method: init.method });

    if (serverPhase === 'timeout') {
      return new Promise((_resolve, reject) => {
        init.signal.addEventListener('abort', () => {
          const abortErr = new Error('aborted');
          abortErr.name = 'AbortError';
          reject(abortErr);
        });
      });
    }

    if (serverPhase === 'down') {
      throw new TypeError('Failed to fetch');
    }

    if (url.endsWith('/health')) {
      if (serverPhase === 'degraded') {
        return jsonResponse({
          status: 'degraded',
          service: 'civicai-routing-api',
          app_version: 'v0.9-dev',
          model_loaded: false,
          model_version: 'v0.9-dev-hybrid-tfidf-logreg',
          dataset_file: 'synthetic_grievance_dataset_v0_7.csv',
          data_classification: 'synthetic_demo',
          checked_at: '2026-12-31T06:20:00.000Z',
          uptime_seconds: 15.2,
          components: { api: 'ok', routing_model: 'unavailable', dataset: 'missing' },
          detail: 'Training dataset file is not available.',
        });
      }
      return jsonResponse({
        status: 'ok',
        service: 'civicai-routing-api',
        app_version: 'v0.9-dev',
        model_loaded: true,
        model_version: 'v0.9-dev-hybrid-tfidf-logreg',
        dataset_file: 'synthetic_grievance_dataset_v0_7.csv',
        data_classification: 'synthetic_demo',
        checked_at:
          serverPhase === 'recovered'
            ? '2026-12-31T06:25:00.000Z'
            : '2026-12-31T06:15:00.000Z',
        uptime_seconds: serverPhase === 'recovered' ? 42.8 : 4.1,
        components: { api: 'ok', routing_model: 'ready', dataset: 'available' },
        detail: null,
      });
    }

    if (url.endsWith('/complaints/classify')) {
      if (serverPhase === 'degraded') {
        return jsonResponse(
          { error_code: 'model_unavailable', message: 'Routing model is not currently available.' },
          503
        );
      }
      const body = JSON.parse(init.body);
      assert.equal(body.complaint_text, 'No water in the tap water line.');
      return jsonResponse({
        app_version: 'v0.9-dev',
        model_version: 'v0.9-dev-hybrid-tfidf-logreg',
        data_classification: 'synthetic_demo',
        source_channel: body.source_channel,
        suggested_label: 'water_supply',
        score: 0.82,
        score_is_calibrated: false,
        second_label: 'drainage',
        second_score: 0.06,
        review_required: false,
        reason_codes: ['no_extra_review_triggered_by_demo_policy'],
        rule_candidates: { water_supply: ['no water', 'tap water'] },
        alternatives: [
          { label: 'water_supply', score: 0.82 },
          { label: 'drainage', score: 0.06 },
          { label: 'roads', score: 0.03 },
        ],
        policy_note: 'Recommendation only.',
        explanation: {
          schema_version: '1.0',
          app_version: 'v0.9-dev',
          predicted_department: 'water_supply',
          routing_method: 'hybrid_agreed',
          rule_evidence: {
            matched: true,
            candidate_count: 1,
            matched_rules: [{ rule_name: 'water_supply', matched_phrases: ['no water', 'tap water'] }],
            vague_phrases_matched: [],
          },
          ml_evidence: {
            available: true,
            predicted_department: 'water_supply',
            score: 0.82,
            score_is_calibrated: false,
            second_department: 'drainage',
            second_score: 0.06,
            score_margin: 0.76,
            alternatives: [
              { label: 'water_supply', score: 0.82 },
              { label: 'drainage', score: 0.06 },
              { label: 'roads', score: 0.03 },
            ],
            top_feature_contributions: [
              {
                feature: 'water',
                tfidf_weight: 0.65,
                model_coefficient: 1.4,
                contribution: 0.91,
                direction: 'supports_predicted_department',
              },
            ],
            evidence_note: 'Linear TF-IDF x Logistic Regression log-odds contributions.',
          },
          rule_ml_agreement: {
            status: 'agree',
            agree: true,
            rule_departments: ['water_supply'],
            ml_department: 'water_supply',
            detail: "Rule evidence and ML prediction agree on 'water_supply'.",
          },
          human_review: {
            required: false,
            reason_codes: ['no_extra_review_triggered_by_demo_policy'],
            reasons: [
              {
                code: 'no_extra_review_triggered_by_demo_policy',
                condition: 'none',
                detail: 'No extra review trigger fired under current thresholds.',
              },
            ],
          },
          summary: 'The model suggestion matches rule evidence for water supply.',
          policy_note: 'Recommendation only.',
          evidence_nature: 'model_and_rule_evidence_not_causal',
        },
      });
    }

    throw new Error(`Unexpected URL: ${url}`);
  };

  // Step 1: Health check loading state is observable before Promise settles.
  const deferredHealth = createDeferred();
  const healthTransitions = [];
  const pendingHealth = executeHealthCheck({
    baseUrl: 'http://127.0.0.1:8000',
    isMockDataMode: true,
    fetchImpl: () => deferredHealth.promise,
    onStateChange: (s) => healthTransitions.push(s.status),
  });
  assert.deepEqual(healthTransitions, [HEALTH_STATES.CHECKING]);
  deferredHealth.resolve(
    jsonResponse({
      status: 'ok',
      model_loaded: true,
      app_version: 'v0.9-dev',
      checked_at: '2026-12-31T06:15:00.000Z',
      uptime_seconds: 4.1,
      components: { api: 'ok', routing_model: 'ready', dataset: 'available' },
    })
  );
  const initialHealth = await pendingHealth;
  assert.deepEqual(healthTransitions, [HEALTH_STATES.CHECKING, HEALTH_STATES.CONNECTED]);
  assert.equal(initialHealth.lastSuccessfulCheckAt, '2026-12-31T06:15:00.000Z');

  // Step 2: Live classification succeeds with verified schema and uncalibrated score.
  const liveOk = await runComplaintClassification({
    formValues: {
      complaintText: 'No water in the tap water line.',
      threshold: 0.55,
      marginThreshold: 0.1,
      sourceChannel: 'Portal',
    },
    useMock: false,
    baseUrl: 'http://127.0.0.1:8000',
    fetchImpl: simulatedFetch,
  });
  assert.equal(liveOk.ok, true);
  assert.equal(liveOk.result.isMock, false);
  assert.equal(liveOk.result.persisted, false);
  assert.equal(liveOk.result.scorePercent, '82.0%');
  assert.equal(liveOk.result.scoreIsCalibrated, false);
  assert.equal(liveOk.result.topAlternatives.length, 3);
  assert.equal(liveOk.result.lowScoreSignals.isLowScore, false);

  // Step 3: Backend degrades -> health reports degraded while preserving lastSuccessfulCheckAt;
  // classification returns 503 unavailable without fake fallback.
  serverPhase = 'degraded';
  const degradedHealth = await executeHealthCheck({
    baseUrl: 'http://127.0.0.1:8000',
    isMockDataMode: true,
    prevState: initialHealth,
    fetchImpl: simulatedFetch,
  });
  assert.equal(degradedHealth.status, HEALTH_STATES.DISCONNECTED);
  assert.equal(degradedHealth.failureKind, 'degraded');
  assert.equal(degradedHealth.lastSuccessfulCheckAt, '2026-12-31T06:15:00.000Z');

  const classify503 = await runComplaintClassification({
    formValues: { complaintText: 'No water in the tap water line.', threshold: 0.55, marginThreshold: 0.1 },
    useMock: false,
    baseUrl: 'http://127.0.0.1:8000',
    fetchImpl: simulatedFetch,
  });
  assert.equal(classify503.ok, false);
  assert.equal(classify503.error.kind, 'unavailable');
  assert.equal(classify503.error.canRetry, true);

  // Step 4: Timeout and complete network outage both fail cleanly with Retry allowed.
  serverPhase = 'timeout';
  const timedOutHealth = await executeHealthCheck({
    baseUrl: 'http://127.0.0.1:8000',
    timeoutMs: 25,
    prevState: degradedHealth,
    fetchImpl: simulatedFetch,
  });
  assert.equal(timedOutHealth.status, HEALTH_STATES.DISCONNECTED);
  assert.equal(timedOutHealth.failureKind, 'timeout');
  assert.equal(timedOutHealth.lastSuccessfulCheckAt, '2026-12-31T06:15:00.000Z');

  serverPhase = 'down';
  const downClassify = await runComplaintClassification({
    formValues: { complaintText: 'No water in the tap water line.', threshold: 0.55, marginThreshold: 0.1 },
    useMock: false,
    baseUrl: 'http://127.0.0.1:8000',
    fetchImpl: simulatedFetch,
  });
  assert.equal(downClassify.ok, false);
  assert.equal(downClassify.error.kind, 'network');
  assert.equal(downClassify.error.canRetry, true);

  // Step 5: Backend recovers -> retry updates lastSuccessfulCheckAt and classification succeeds.
  serverPhase = 'recovered';
  const recoveredHealth = await executeHealthCheck({
    baseUrl: 'http://127.0.0.1:8000',
    prevState: timedOutHealth,
    fetchImpl: simulatedFetch,
  });
  assert.equal(recoveredHealth.status, HEALTH_STATES.CONNECTED);
  assert.equal(recoveredHealth.lastSuccessfulCheckAt, '2026-12-31T06:25:00.000Z');

  const recoveredClassify = await runComplaintClassification({
    formValues: {
      complaintText: 'No water in the tap water line.',
      threshold: 0.55,
      marginThreshold: 0.1,
      sourceChannel: 'Portal',
    },
    useMock: false,
    baseUrl: 'http://127.0.0.1:8000',
    fetchImpl: simulatedFetch,
  });
  assert.equal(recoveredClassify.ok, true);
  assert.equal(recoveredClassify.result.suggestedLabel, 'water_supply');
  assert.ok(requests.length >= 6);
});
