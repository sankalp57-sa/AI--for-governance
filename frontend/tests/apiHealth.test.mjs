import test from 'node:test';
import assert from 'node:assert/strict';
import { ApiError } from '../src/services/api.js';
import {
  DEFAULT_HEALTH_POLL_INTERVAL_MS,
  HEALTH_STATES,
  executeHealthCheck,
  formatHealthTimestamp,
  formatUptime,
  interpretHealthError,
  interpretHealthResponse,
  probeBackendHealth,
  reduceHealthState,
} from '../src/utils/apiHealth.js';

test('probeBackendHealth always forces live mode when calling checkHealth', async () => {
  let receivedOptions = null;
  const stubCheckHealth = async (options) => {
    receivedOptions = options;
    return { status: 'ok', model_loaded: true, app_version: 'v0.9-dev' };
  };

  const result = await probeBackendHealth({
    checkHealthFn: stubCheckHealth,
    baseUrl: 'http://127.0.0.1:8000',
    timeoutMs: 3200,
  });

  assert.equal(DEFAULT_HEALTH_POLL_INTERVAL_MS, 30000);
  assert.equal(result.status, 'ok');
  assert.equal(receivedOptions.useMock, false);
  assert.equal(receivedOptions.baseUrl, 'http://127.0.0.1:8000');
  assert.equal(receivedOptions.timeoutMs, 3200);
});

test('executeHealthCheck transitions Checking -> Connected and captures structured metadata', async () => {
  const transitions = [];
  const serverCheckedAt = '2026-12-31T05:45:12.000Z';
  const fetchImpl = async () => ({
    ok: true,
    status: 200,
    headers: { get: (k) => (k.toLowerCase() === 'content-type' ? 'application/json' : null) },
    json: async () => ({
      status: 'ok',
      model_loaded: true,
      app_version: 'v0.9-dev',
      checked_at: serverCheckedAt,
      uptime_seconds: 125.4,
      components: {
        api: 'ok',
        routing_model: 'ready',
        dataset: 'available',
      },
    }),
  });

  const finalState = await executeHealthCheck({
    isMockDataMode: true,
    baseUrl: 'http://127.0.0.1:8000',
    fetchImpl,
    onStateChange: (state) => transitions.push(state.status),
  });

  assert.deepEqual(transitions, [HEALTH_STATES.CHECKING, HEALTH_STATES.CONNECTED]);
  assert.equal(finalState.status, HEALTH_STATES.CONNECTED);
  assert.equal(finalState.label, 'Connected');
  assert.equal(finalState.failureKind, null);
  assert.equal(finalState.isMockDataMode, true);
  assert.equal(finalState.isLiveProbe, true);
  assert.equal(finalState.backendVersion, 'v0.9-dev');
  assert.equal(finalState.modelLoaded, true);
  assert.equal(finalState.uptimeSeconds, 125.4);
  assert.deepEqual(finalState.components, {
    api: 'ok',
    routing_model: 'ready',
    dataset: 'available',
  });
  assert.equal(finalState.lastSuccessfulCheckAt, serverCheckedAt);
  assert.equal(typeof finalState.latencyMs, 'number');
  assert.match(finalState.detail, /v0\.9-dev/);
});

test('never confuses mock health responses or degraded backend with Connected or lastSuccessfulCheckAt', () => {
  const mockResult = interpretHealthResponse({
    status: 'ok',
    model_loaded: true,
    app_version: 'v0.9-dev',
    source: 'mock',
  });
  assert.equal(mockResult.status, HEALTH_STATES.DISCONNECTED);
  assert.equal(mockResult.label, 'Disconnected');
  assert.equal(mockResult.failureKind, 'mock_response');
  assert.equal(mockResult.isLiveProbe, false);
  assert.equal(mockResult.isMockDataMode, true);
  assert.match(mockResult.detail, /mock/i);

  const afterMock = reduceHealthState({ lastSuccessfulCheckAt: null }, mockResult);
  assert.equal(afterMock.lastSuccessfulCheckAt, null);

  const degradedResult = interpretHealthResponse(
    {
      status: 'degraded',
      model_loaded: false,
      detail: 'Training dataset file is not available.',
      components: { api: 'ok', routing_model: 'unavailable', dataset: 'missing' },
    },
    { isMockDataMode: false }
  );
  assert.equal(degradedResult.status, HEALTH_STATES.DISCONNECTED);
  assert.equal(degradedResult.failureKind, 'degraded');
  assert.equal(degradedResult.modelLoaded, false);
  assert.equal(degradedResult.errorCode, 'model_unavailable');
  assert.equal(degradedResult.isMockDataMode, false);
  assert.equal(degradedResult.detail, 'Training dataset file is not available.');

  const invalidResult = interpretHealthResponse(null);
  assert.equal(invalidResult.status, HEALTH_STATES.DISCONNECTED);
  assert.equal(invalidResult.failureKind, 'invalid_response');
  assert.equal(invalidResult.errorCode, 'invalid_response');
});

test('preserves lastSuccessfulCheckAt across network failure and updates on recovery', async () => {
  let attempt = 0;
  const tsFirst = '2026-12-31T05:40:00.000Z';
  const tsRecovered = '2026-12-31T05:42:00.000Z';
  const fetchImpl = async () => {
    attempt += 1;
    if (attempt === 2) {
      throw new TypeError('Failed to fetch');
    }
    return {
      ok: true,
      status: 200,
      headers: { get: (k) => (k.toLowerCase() === 'content-type' ? 'application/json' : null) },
      json: async () => ({
        status: 'ok',
        model_loaded: true,
        app_version: 'v0.9-dev',
        checked_at: attempt === 1 ? tsFirst : tsRecovered,
      }),
    };
  };

  const firstResult = await executeHealthCheck({
    baseUrl: 'http://127.0.0.1:8000',
    isMockDataMode: true,
    fetchImpl,
  });
  assert.equal(firstResult.status, HEALTH_STATES.CONNECTED);
  assert.equal(firstResult.lastSuccessfulCheckAt, tsFirst);

  const failTransitions = [];
  const failedResult = await executeHealthCheck({
    baseUrl: 'http://127.0.0.1:8000',
    isMockDataMode: true,
    fetchImpl,
    prevState: firstResult,
    onStateChange: (state) => failTransitions.push(state.status),
  });
  assert.deepEqual(failTransitions, [HEALTH_STATES.CHECKING, HEALTH_STATES.DISCONNECTED]);
  assert.equal(failedResult.status, HEALTH_STATES.DISCONNECTED);
  assert.equal(failedResult.failureKind, 'network');
  assert.equal(failedResult.errorCode, 'network_error');
  assert.equal(failedResult.lastSuccessfulCheckAt, tsFirst);

  const recoveredResult = await executeHealthCheck({
    baseUrl: 'http://127.0.0.1:8000',
    isMockDataMode: true,
    fetchImpl,
    prevState: failedResult,
  });
  assert.equal(attempt, 3);
  assert.equal(recoveredResult.status, HEALTH_STATES.CONNECTED);
  assert.equal(recoveredResult.lastSuccessfulCheckAt, tsRecovered);
});

test('interpretHealthError distinguishes timeout from network failure and formatters handle nulls', () => {
  const timeoutState = interpretHealthError(
    new ApiError('Request timed out after 5000ms.', {
      errorCode: 'timeout',
      isTimeout: true,
    }),
    { isMockDataMode: false }
  );
  assert.equal(timeoutState.status, HEALTH_STATES.DISCONNECTED);
  assert.equal(timeoutState.failureKind, 'timeout');
  assert.equal(timeoutState.errorCode, 'timeout');

  const networkState = interpretHealthError(
    new ApiError('Unable to reach backend.', {
      errorCode: 'network_error',
      isNetworkError: true,
    }),
    { isMockDataMode: true }
  );
  assert.equal(networkState.failureKind, 'network');

  assert.equal(formatHealthTimestamp(null), 'Never');
  assert.equal(formatHealthTimestamp('not-a-date'), 'Never');
  assert.notEqual(formatHealthTimestamp('2026-12-31T05:45:00.000Z'), 'Never');

  assert.equal(formatUptime(null), null);
  assert.equal(formatUptime(42), '42s');
  assert.equal(formatUptime(125), '2m 5s');
  assert.equal(formatUptime(3720), '1h 2m');
});
