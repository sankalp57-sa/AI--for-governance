/**
 * Pure helpers for real-time FastAPI backend health monitoring without
 * confusing mock-data mode with an actual backend connection.
 */
import { API_BASE_URL, USE_MOCK_API, toApiError } from '../services/api.js';
import { checkHealth } from '../services/complaintService.js';

export const DEFAULT_HEALTH_TIMEOUT_MS = 5000;
export const DEFAULT_HEALTH_POLL_INTERVAL_MS = 30000;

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
  lastSuccessfulCheckAt = null,
  lastCheckedAt = null,
} = {}) {
  return {
    status: HEALTH_STATES.CHECKING,
    label: HEALTH_LABELS[HEALTH_STATES.CHECKING],
    detail: `Checking ${baseUrl}/health...`,
    failureKind: null,
    backendVersion: null,
    modelLoaded: null,
    uptimeSeconds: null,
    components: null,
    latencyMs: null,
    errorCode: null,
    isMockDataMode: Boolean(isMockDataMode),
    isLiveProbe: true,
    checkedAt: lastCheckedAt,
    lastCheckedAt,
    lastSuccessfulCheckAt,
  };
}

export function formatHealthTimestamp(isoString) {
  if (!isoString || typeof isoString !== 'string') {
    return 'Never';
  }
  const date = new Date(isoString);
  if (Number.isNaN(date.getTime())) {
    return 'Never';
  }
  return date.toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

export function formatUptime(uptimeSeconds) {
  if (typeof uptimeSeconds !== 'number' || !Number.isFinite(uptimeSeconds) || uptimeSeconds < 0) {
    return null;
  }
  const total = Math.floor(uptimeSeconds);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const seconds = total % 60;
  if (hours > 0) return `${hours}h ${minutes}m`;
  if (minutes > 0) return `${minutes}m ${seconds}s`;
  return `${seconds}s`;
}

function isValidIsoTimestamp(value) {
  return typeof value === 'string' && !Number.isNaN(new Date(value).getTime());
}

/**
 * Map a health response payload to Connected / Disconnected state.
 * A synthetic mock response is never treated as a live backend connection.
 */
export function interpretHealthResponse(
  response,
  {
    isMockDataMode = USE_MOCK_API,
    baseUrl = API_BASE_URL,
    checkedAt = new Date().toISOString(),
    latencyMs = null,
  } = {}
) {
  const safeLatency =
    typeof latencyMs === 'number' && Number.isFinite(latencyMs) && latencyMs >= 0
      ? Math.round(latencyMs)
      : null;

  if (!response || typeof response !== 'object' || Array.isArray(response)) {
    return {
      status: HEALTH_STATES.DISCONNECTED,
      label: HEALTH_LABELS[HEALTH_STATES.DISCONNECTED],
      detail: `Received an invalid health response from ${baseUrl}/health.`,
      failureKind: 'invalid_response',
      backendVersion: null,
      modelLoaded: false,
      uptimeSeconds: null,
      components: null,
      latencyMs: safeLatency,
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
      failureKind: 'mock_response',
      backendVersion: response.app_version || null,
      modelLoaded: null,
      uptimeSeconds: null,
      components: null,
      latencyMs: null,
      errorCode: 'mock_response',
      isMockDataMode: true,
      isLiveProbe: false,
      checkedAt,
    };
  }

  const resolvedCheckedAt = isValidIsoTimestamp(response.checked_at)
    ? response.checked_at
    : checkedAt;
  const uptimeSeconds =
    typeof response.uptime_seconds === 'number' &&
    Number.isFinite(response.uptime_seconds) &&
    response.uptime_seconds >= 0
      ? response.uptime_seconds
      : null;
  const components =
    response.components &&
    typeof response.components === 'object' &&
    !Array.isArray(response.components)
      ? response.components
      : null;

  const modelLoaded = response.model_loaded !== false;
  if (response.status === 'ok' && modelLoaded) {
    const versionSuffix = response.app_version ? ` (${response.app_version})` : '';
    return {
      status: HEALTH_STATES.CONNECTED,
      label: HEALTH_LABELS[HEALTH_STATES.CONNECTED],
      detail: `Live FastAPI backend reachable${versionSuffix}.`,
      failureKind: null,
      backendVersion: response.app_version || null,
      modelLoaded: true,
      uptimeSeconds,
      components,
      latencyMs: safeLatency,
      errorCode: null,
      isMockDataMode: Boolean(isMockDataMode),
      isLiveProbe: true,
      checkedAt: resolvedCheckedAt,
    };
  }

  if (response.status === 'degraded' || response.model_loaded === false) {
    return {
      status: HEALTH_STATES.DISCONNECTED,
      label: HEALTH_LABELS[HEALTH_STATES.DISCONNECTED],
      detail: response.detail || 'Backend is reachable, but the routing model is not loaded.',
      failureKind: 'degraded',
      backendVersion: response.app_version || null,
      modelLoaded: false,
      uptimeSeconds,
      components,
      latencyMs: safeLatency,
      errorCode: 'model_unavailable',
      isMockDataMode: Boolean(isMockDataMode),
      isLiveProbe: true,
      checkedAt: resolvedCheckedAt,
    };
  }

  return {
    status: HEALTH_STATES.DISCONNECTED,
    label: HEALTH_LABELS[HEALTH_STATES.DISCONNECTED],
    detail: `Unexpected backend health status: ${String(response.status || 'unknown')}.`,
    failureKind: 'invalid_response',
    backendVersion: response.app_version || null,
    modelLoaded: response.model_loaded ?? null,
    uptimeSeconds,
    components,
    latencyMs: safeLatency,
    errorCode: 'unexpected_status',
    isMockDataMode: Boolean(isMockDataMode),
    isLiveProbe: true,
    checkedAt: resolvedCheckedAt,
  };
}

/**
 * Map a thrown fetch/timeout/API error into a safe Disconnected state
 * while preserving the specific failure kind (timeout vs connection failure).
 */
export function interpretHealthError(
  error,
  { isMockDataMode = USE_MOCK_API, checkedAt = new Date().toISOString() } = {}
) {
  const normalized = toApiError(error);
  let failureKind = 'http_error';
  if (normalized.isTimeout || normalized.errorCode === 'timeout') {
    failureKind = 'timeout';
  } else if (normalized.isNetworkError || normalized.errorCode === 'network_error') {
    failureKind = 'network';
  }

  return {
    status: HEALTH_STATES.DISCONNECTED,
    label: HEALTH_LABELS[HEALTH_STATES.DISCONNECTED],
    detail: normalized.message || 'Unable to reach the CivicAI backend API.',
    failureKind,
    backendVersion: null,
    modelLoaded: false,
    uptimeSeconds: null,
    components: null,
    latencyMs: null,
    errorCode: normalized.errorCode || 'network_error',
    isMockDataMode: Boolean(isMockDataMode),
    isLiveProbe: true,
    checkedAt,
  };
}

/**
 * Merge a new health-check transition into prior state while preserving
 * `lastSuccessfulCheckAt` across subsequent failures or checks.
 * Mock responses never update `lastSuccessfulCheckAt`.
 */
export function reduceHealthState(prevState, nextState) {
  const prevLastSuccess = prevState?.lastSuccessfulCheckAt || null;
  const prevLastChecked = prevState?.lastCheckedAt || null;

  const isLiveSuccess =
    nextState?.status === HEALTH_STATES.CONNECTED && nextState?.isLiveProbe !== false;

  const lastSuccessfulCheckAt = isLiveSuccess
    ? nextState.checkedAt || new Date().toISOString()
    : prevLastSuccess;

  const lastCheckedAt =
    nextState?.status === HEALTH_STATES.CHECKING
      ? prevLastChecked
      : nextState?.checkedAt || prevLastChecked;

  return {
    ...nextState,
    lastCheckedAt,
    lastSuccessfulCheckAt,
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
 * without throwing errors, preserving `lastSuccessfulCheckAt` via `prevState`.
 */
export async function executeHealthCheck({
  checkHealthFn = checkHealth,
  isMockDataMode = USE_MOCK_API,
  baseUrl = API_BASE_URL,
  timeoutMs = DEFAULT_HEALTH_TIMEOUT_MS,
  fetchImpl = undefined,
  prevState = null,
  onStateChange = undefined,
} = {}) {
  const checkingState = reduceHealthState(
    prevState,
    createCheckingState({
      isMockDataMode,
      baseUrl,
      lastSuccessfulCheckAt: prevState?.lastSuccessfulCheckAt || null,
      lastCheckedAt: prevState?.lastCheckedAt || null,
    })
  );
  if (typeof onStateChange === 'function') {
    onStateChange(checkingState);
  }

  const startedAt = Date.now();
  try {
    const response = await probeBackendHealth({
      checkHealthFn,
      baseUrl,
      timeoutMs,
      fetchImpl,
    });
    const latencyMs = Math.max(0, Date.now() - startedAt);
    const interpreted = interpretHealthResponse(response, {
      isMockDataMode,
      baseUrl,
      latencyMs,
    });
    const nextState = reduceHealthState(checkingState, interpreted);
    if (typeof onStateChange === 'function') {
      onStateChange(nextState);
    }
    return nextState;
  } catch (err) {
    const interpreted = interpretHealthError(err, { isMockDataMode });
    const errorState = reduceHealthState(checkingState, interpreted);
    if (typeof onStateChange === 'function') {
      onStateChange(errorState);
    }
    return errorState;
  }
}
