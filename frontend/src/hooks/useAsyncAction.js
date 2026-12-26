import { useCallback, useEffect, useRef, useState } from 'react';
import { toApiError } from '../services/api.js';

/**
 * Reusable loading/error state hook for async API calls.
 * Protects against out-of-order responses and updates after unmount.
 */
export function useAsyncAction(asyncFn) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const requestIdRef = useRef(0);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const execute = useCallback(
    async (...args) => {
      const requestId = ++requestIdRef.current;
      setLoading(true);
      setError(null);
      try {
        const result = await asyncFn(...args);
        if (mountedRef.current && requestId === requestIdRef.current) {
          setData(result);
          setLoading(false);
        }
        return result;
      } catch (err) {
        const normalized = toApiError(err);
        if (mountedRef.current && requestId === requestIdRef.current) {
          setError(normalized);
          setLoading(false);
        }
        throw normalized;
      }
    },
    [asyncFn]
  );

  const reset = useCallback(() => {
    requestIdRef.current += 1;
    setData(null);
    setLoading(false);
    setError(null);
  }, []);

  return { data, loading, error, execute, reset };
}
