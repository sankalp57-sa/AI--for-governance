import test from 'node:test';
import assert from 'node:assert/strict';
import { ApiError } from '../src/services/api.js';
import {
  HEALTH_STATES,
  executeHealthCheck,
  interpretHealthError,
  interpretHealthResponse,
  probeBackendHealth,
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

  assert.equal(result.status, 'ok');
  assert.equal(receivedOptions.useMock, false);
  assert.equal(receivedOptions.baseUrl, 'http://127.0.0.1:8000');
  assert.equal(receivedOptions.timeoutMs, 3200);
});

test('executeHealthCheck transitions Checking -> Connected on healthy live response', async () => {
  const transitions = [];
  const fetchImpl = async () => ({
    ok: true,
    status: 200,
    headers: { get: (k) => (k.toLowerCase() === 'content-type' ? 'application/json' : null) },
    json: async () => ({
      status: 'ok',
      model_loaded: true,
      app_version: 'v0.9-dev',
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
  assert.equal(finalState.isMockDataMode, true);
  assert.equal(finalState.isLiveProbe, true);
  assert.equal(finalState.backendVersion, 'v0.9-dev');
  assert.equal(finalState.modelLoaded, true);
  assert.match(finalState.detail, /v0\.9-dev/);
});

test('never confuses mock health responses or degraded backend with Connected', () => {
  const mockResult = interpretHealthResponse({
    status: 'ok',
    model_loaded: true,
    app_version: 'v0.9-dev',
    source: 'mock',
  });
  assert.equal(mockResult.status, HEALTH_STATES.DISCONNECTED);
  assert.equal(mockResult.label, 'Disconnected');
  assert.equal(mockResult.isLiveProbe, false);
  assert.equal(mockResult.isMockDataMode, true);
  assert.match(mockResult.detail, /mock/i);

  const degradedResult = interpretHealthResponse(
    {
      status: 'degraded',
      model_loaded: false,
      detail: 'Training dataset file is not available.',
    },
    { isMockDataMode: false }
  );
  assert.equal(degradedResult.status, HEALTH_STATES.DISCONNECTED);
  assert.equal(degradedResult.modelLoaded, false);
  assert.equal(degradedResult.errorCode, 'model_unavailable');
  assert.equal(degradedResult.isMockDataMode, false);
  assert.equal(degradedResult.detail, 'Training dataset file is not available.');

  const invalidResult = interpretHealthResponse(null);
  assert.equal(invalidResult.status, HEALTH_STATES.DISCONNECTED);
  assert.equal(invalidResult.errorCode, 'invalid_response');
});

test('executeHealthCheck handles network errors without throwing and supports retry recovery', async () => {
  let attempt = 0;
  const fetchImpl = async () => {
    attempt += 1;
    if (attempt === 1) {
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
      }),
    };
  };

  const firstTransitions = [];
  const firstResult = await executeHealthCheck({
    baseUrl: 'http://127.0.0.1:8000',
    isMockDataMode: true,
    fetchImpl,
    onStateChange: (state) => firstTransitions.push(state.status),
  });

  assert.deepEqual(firstTransitions, [HEALTH_STATES.CHECKING, HEALTH_STATES.DISCONNECTED]);
  assert.equal(firstResult.status, HEALTH_STATES.DISCONNECTED);
  assert.equal(firstResult.label, 'Disconnected');
  assert.equal(firstResult.errorCode, 'network_error');

  const retryTransitions = [];
  const retryResult = await executeHealthCheck({
    baseUrl: 'http://127.0.0.1:8000',
    isMockDataMode: true,
    fetchImpl,
    onStateChange: (state) => retryTransitions.push(state.status),
  });

  assert.equal(attempt, 2);
  assert.deepEqual(retryTransitions, [HEALTH_STATES.CHECKING, HEALTH_STATES.CONNECTED]);
  assert.equal(retryResult.status, HEALTH_STATES.CONNECTED);
  assert.equal(retryResult.label, 'Connected');
  assert.equal(retryResult.isMockDataMode, true);
});

test('interpretHealthError maps timeout ApiError cleanly', () => {
  const state = interpretHealthError(
    new ApiError('Request timed out after 5000ms.', {
      errorCode: 'timeout',
      isTimeout: true,
    }),
    { isMockDataMode: false }
  );

  assert.equal(state.status, HEALTH_STATES.DISCONNECTED);
  assert.equal(state.label, 'Disconnected');
  assert.equal(state.errorCode, 'timeout');
  assert.equal(state.isMockDataMode, false);
  assert.match(state.detail, /timed out/i);
});
