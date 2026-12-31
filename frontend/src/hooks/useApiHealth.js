import { useCallback, useEffect, useRef, useState } from 'react';
import { API_BASE_URL, USE_MOCK_API } from '../services/api.js';
import { checkHealth } from '../services/complaintService.js';
import { useAsyncAction } from './useAsyncAction.js';
import {
  DEFAULT_HEALTH_POLL_INTERVAL_MS,
  DEFAULT_HEALTH_TIMEOUT_MS,
  HEALTH_STATES,
  createCheckingState,
  interpretHealthError,
  interpretHealthResponse,
  probeBackendHealth,
  reduceHealthState,
} from '../utils/apiHealth.js';

/**
 * Real-time FastAPI backend health monitor.
 * Reuses `useAsyncAction` and `checkHealth({ useMock: false })` so mock-data
 * mode is never displayed as live system status. Preserves the timestamp of the
 * last successful live check across subsequent failures and polls periodically
 * while the browser tab is visible.
 */
export function useApiHealth({
  checkHealthFn = checkHealth,
  isMockDataMode = USE_MOCK_API,
  baseUrl = API_BASE_URL,
  timeoutMs = DEFAULT_HEALTH_TIMEOUT_MS,
  pollIntervalMs = DEFAULT_HEALTH_POLL_INTERVAL_MS,
  autoCheck = true,
} = {}) {
  const mountedRef = useRef(true);
  const inFlightRef = useRef(false);
  const requestSeqRef = useRef(0);

  const [healthState, setHealthState] = useState(() =>
    createCheckingState({ isMockDataMode, baseUrl })
  );

  const performCheck = useCallback(async () => {
    const startedAt = Date.now();
    const response = await probeBackendHealth({ checkHealthFn, baseUrl, timeoutMs });
    return { response, latencyMs: Math.max(0, Date.now() - startedAt) };
  }, [checkHealthFn, baseUrl, timeoutMs]);

  const { loading, execute } = useAsyncAction(performCheck);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const runCheck = useCallback(
    async ({ skipIfInFlight = false } = {}) => {
      if (skipIfInFlight && inFlightRef.current) {
        return null;
      }

      const seq = ++requestSeqRef.current;
      inFlightRef.current = true;

      if (mountedRef.current) {
        setHealthState((prev) =>
          reduceHealthState(
            prev,
            createCheckingState({
              isMockDataMode,
              baseUrl,
              lastSuccessfulCheckAt: prev.lastSuccessfulCheckAt,
              lastCheckedAt: prev.lastCheckedAt,
            })
          )
        );
      }

      try {
        const { response, latencyMs } = await execute();
        const interpreted = interpretHealthResponse(response, {
          isMockDataMode,
          baseUrl,
          latencyMs,
        });
        if (mountedRef.current && seq === requestSeqRef.current) {
          setHealthState((prev) => reduceHealthState(prev, interpreted));
        }
        return interpreted;
      } catch (err) {
        const interpreted = interpretHealthError(err, { isMockDataMode });
        if (mountedRef.current && seq === requestSeqRef.current) {
          setHealthState((prev) => reduceHealthState(prev, interpreted));
        }
        return interpreted;
      } finally {
        if (seq === requestSeqRef.current) {
          inFlightRef.current = false;
        }
      }
    },
    [execute, isMockDataMode, baseUrl]
  );

  const retry = useCallback(() => runCheck({ skipIfInFlight: false }), [runCheck]);

  useEffect(() => {
    if (!autoCheck) {
      return undefined;
    }

    runCheck({ skipIfInFlight: true });

    if (!pollIntervalMs || pollIntervalMs <= 0) {
      return undefined;
    }

    const intervalId = setInterval(() => {
      if (typeof document === 'undefined' || document.visibilityState !== 'hidden') {
        runCheck({ skipIfInFlight: true });
      }
    }, pollIntervalMs);

    const handleVisibilityChange = () => {
      if (document.visibilityState === 'visible') {
        runCheck({ skipIfInFlight: true });
      }
    };

    if (typeof document !== 'undefined' && typeof document.addEventListener === 'function') {
      document.addEventListener('visibilitychange', handleVisibilityChange);
    }

    return () => {
      clearInterval(intervalId);
      if (typeof document !== 'undefined' && typeof document.removeEventListener === 'function') {
        document.removeEventListener('visibilitychange', handleVisibilityChange);
      }
    };
  }, [autoCheck, pollIntervalMs, runCheck]);

  const isChecking = loading || healthState.status === HEALTH_STATES.CHECKING;

  return {
    ...healthState,
    status: isChecking ? HEALTH_STATES.CHECKING : healthState.status,
    label: isChecking ? 'Checking' : healthState.label,
    isChecking,
    pollIntervalMs: autoCheck && pollIntervalMs > 0 ? pollIntervalMs : 0,
    retry,
  };
}
