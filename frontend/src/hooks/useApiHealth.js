import { useCallback, useEffect } from 'react';
import { API_BASE_URL, USE_MOCK_API } from '../services/api.js';
import { checkHealth } from '../services/complaintService.js';
import { useAsyncAction } from './useAsyncAction.js';
import {
  DEFAULT_HEALTH_TIMEOUT_MS,
  HEALTH_STATES,
  createCheckingState,
  interpretHealthError,
  interpretHealthResponse,
  probeBackendHealth,
} from '../utils/apiHealth.js';

/**
 * Monitor live FastAPI backend connectivity on mount and on manual Retry.
 * Reuses `useAsyncAction` and `checkHealth()` while forcing `useMock: false`
 * so synthetic mock data is never misrepresented as a live connection.
 */
export function useApiHealth({
  checkHealthFn = checkHealth,
  isMockDataMode = USE_MOCK_API,
  baseUrl = API_BASE_URL,
  timeoutMs = DEFAULT_HEALTH_TIMEOUT_MS,
  autoCheck = true,
} = {}) {
  const performCheck = useCallback(
    () => probeBackendHealth({ checkHealthFn, baseUrl, timeoutMs }),
    [checkHealthFn, baseUrl, timeoutMs]
  );

  const { data, loading, error, execute } = useAsyncAction(performCheck);

  const retry = useCallback(async () => {
    try {
      const response = await execute();
      return interpretHealthResponse(response, { isMockDataMode, baseUrl });
    } catch (err) {
      return interpretHealthError(err, { isMockDataMode });
    }
  }, [execute, isMockDataMode, baseUrl]);

  useEffect(() => {
    if (autoCheck) {
      retry();
    }
  }, [autoCheck, retry]);

  let health;
  if (loading || (!data && !error)) {
    health = createCheckingState({ isMockDataMode, baseUrl });
  } else if (error) {
    health = interpretHealthError(error, { isMockDataMode });
  } else {
    health = interpretHealthResponse(data, { isMockDataMode, baseUrl });
  }

  return {
    ...health,
    isChecking: health.status === HEALTH_STATES.CHECKING,
    retry,
  };
}
