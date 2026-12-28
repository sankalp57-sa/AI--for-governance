/**
 * Pure helpers for monitoring live FastAPI backend connectivity without
 * confusing mock-data mode with an actual backend connection.
 */
import { API_BASE_URL, USE_MOCK_API, toApiError } from '../services/api.js';
import { checkHealth } from '../services/complaintService.js';

export const DEFAULT_HEALTH_TIMEOUT_MS = 5000;

export const HEALTH_STATES = Object.freeze({
  CHECKING: 'checking',
  CONNECTED: 'connected',
  DISCONNECTED: 'disconnected',
});

export const HEALTH_LABELS = Object.freeze({
  [HEALTH_STATES.CHECKING]: 'Checking',
  [HEALTH_STATES.CONNECTED]: 'Connected',
  [HEALTH_STATES.DISCONNECTED]: 'Disconnected',
});

export function createCheckingState({
  isMockDataMode = USE_MOCK_API,
  baseUrl = API_BASE_URL,
} = {}) {
  return {
    status: HEALTH_STATES.CHECKING,
    label: HEALTH_LABELS[HEALTH_STATES.CHECKING],
    detail: `Checking ${baseUrl}/health...`,
    backendVersion: null,
    modelLoaded: null,
    errorCode: null,
    isMockDataMode: Boolean(isMockDataMode),
    isLiveProbe: true,
    checkedAt: null,
  };
}

/**
 * Map a health response payload to Connected / Disconnected state.
 * A synthetic mock response is never treated as a live backend connection.
 */
export function interpretHealthResponse(
  response,
  { isMockDataMode = USE_MOCK_API, baseUrl = API_BASE_URL, checkedAt = new Date().toISOString() } = {}
) {
  if (!response || typeof response !== 'object') {
    return {
      status: HEALTH_STATES.DISCONNECTED,
      label: HEALTH_LABELS[HEALTH_STATES.DISCONNECTED],
      detail: `Received an invalid health response from ${baseUrl}/health.`,
      backendVersion: null,
      modelLoaded: false,
      errorCode: 'invalid_response',
      isMockDataMode: Boolean(isMockDataMode),
      isLiveProbe: true,
      checkedAt,
    };
  }

  if (response.source === 'mock') {
    return {
      status: HEALTH_STATES.DISCONNECTED,
      label: HEALTH_LABELS[HEALTH_STATES.DISCONNECTED],
      detail: 'Mock response returned; live backend connectivity was not verified.',
      backendVersion: response.app_version || null,
      modelLoaded: null,
      errorCode: 'mock_response',
      isMockDataMode: true,
      isLiveProbe: false,
      checkedAt,
    };
  }

  const modelLoaded = response.model_loaded !== false;
  if (response.status === 'ok' && modelLoaded) {
    const versionSuffix = response.app_version ? ` (${response.app_version})` : '';
    return {
      status: HEALTH_STATES.CONNECTED,
      label: HEALTH_LABELS[HEALTH_STATES.CONNECTED],
      detail: `Live FastAPI backend reachable${versionSuffix}.`,
      backendVersion: response.app_version || null,
      modelLoaded: true,
      errorCode: null,
      isMockDataMode: Boolean(isMockDataMode),
      isLiveProbe: true,
      checkedAt,
    };
  }

  if (response.status === 'degraded' || response.model_loaded === false) {
    return {
      status: HEALTH_STATES.DISCONNECTED,
      label: HEALTH_LABELS[HEALTH_STATES.DISCONNECTED],
      detail: response.detail || 'Backend is reachable, but the routing model is not loaded.',
      backendVersion: response.app_version || null,
      modelLoaded: false,
      errorCode: 'model_unavailable',
      isMockDataMode: Boolean(isMockDataMode),
      isLiveProbe: true,
      checkedAt,
    };
  }

  return {
    status: HEALTH_STATES.DISCONNECTED,
    label: HEALTH_LABELS[HEALTH_STATES.DISCONNECTED],
    detail: `Unexpected backend health status: ${String(response.status || 'unknown')}.`,
    backendVersion: response.app_version || null,
    modelLoaded: response.model_loaded ?? null,
    errorCode: 'unexpected_status',
    isMockDataMode: Boolean(isMockDataMode),
    isLiveProbe: true,
    checkedAt,
  };
}

/**
 * Map a thrown fetch/timeout/API error into a safe Disconnected state.
 */
export function interpretHealthError(
  error,
  { isMockDataMode = USE_MOCK_API, checkedAt = new Date().toISOString() } = {}
) {
  const normalized = toApiError(error);
  return {
    status: HEALTH_STATES.DISCONNECTED,
    label: HEALTH_LABELS[HEALTH_STATES.DISCONNECTED],
    detail: normalized.message || 'Unable to reach the CivicAI backend API.',
    backendVersion: null,
    modelLoaded: false,
    errorCode: normalized.errorCode || 'network_error',
    isMockDataMode: Boolean(isMockDataMode),
    isLiveProbe: true,
    checkedAt,
  };
}

/**
 * Always force live mode (`useMock: false`) when probing backend connectivity,
 * reusing the existing `checkHealth()` service function.
 */
export async function probeBackendHealth({
  checkHealthFn = checkHealth,
  baseUrl = API_BASE_URL,
  timeoutMs = DEFAULT_HEALTH_TIMEOUT_MS,
  fetchImpl = undefined,
} = {}) {
  const options = {
    useMock: false,
    baseUrl,
    timeoutMs,
  };
  if (fetchImpl !== undefined) {
    options.fetchImpl = fetchImpl;
  }
  return checkHealthFn(options);
}

/**
 * Execute a full health-check cycle (Checking -> Connected | Disconnected)
 * without throwing errors, suitable for retry workflows and automated tests.
 */
export async function executeHealthCheck({
  checkHealthFn = checkHealth,
  isMockDataMode = USE_MOCK_API,
  baseUrl = API_BASE_URL,
  timeoutMs = DEFAULT_HEALTH_TIMEOUT_MS,
  fetchImpl = undefined,
  onStateChange = undefined,
} = {}) {
  const checkingState = createCheckingState({ isMockDataMode, baseUrl });
  if (typeof onStateChange === 'function') {
    onStateChange(checkingState);
  }

  try {
    const response = await probeBackendHealth({
      checkHealthFn,
      baseUrl,
      timeoutMs,
      fetchImpl,
    });
    const nextState = interpretHealthResponse(response, { isMockDataMode, baseUrl });
    if (typeof onStateChange === 'function') {
      onStateChange(nextState);
    }
    return nextState;
  } catch (err) {
    const errorState = interpretHealthError(err, { isMockDataMode });
    if (typeof onStateChange === 'function') {
      onStateChange(errorState);
    }
    return errorState;
  }
}
