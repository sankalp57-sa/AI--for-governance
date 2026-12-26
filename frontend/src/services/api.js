/**
 * Centralized fetch-based API client for the CivicAI frontend.
 * Uses Vite environment variables (`VITE_API_BASE_URL`, `VITE_USE_MOCK_API`)
 * with safe fallbacks so modules remain testable under Node as well as Vite.
 */

const DEFAULT_API_BASE_URL = 'http://127.0.0.1:8000';
const DEFAULT_TIMEOUT_MS = 15000;

function readViteEnv(key, fallback) {
  try {
    if (typeof import.meta !== 'undefined' && import.meta.env && key in import.meta.env) {
      const value = import.meta.env[key];
      return value === undefined || value === '' ? fallback : value;
    }
  } catch {
    // Ignore environments that do not expose import.meta.env
  }
  return fallback;
}

export function normalizeBaseUrl(rawUrl) {
  return String(rawUrl || DEFAULT_API_BASE_URL).trim().replace(/\/+$/, '');
}

export const API_BASE_URL = normalizeBaseUrl(
  readViteEnv('VITE_API_BASE_URL', DEFAULT_API_BASE_URL)
);

export const USE_MOCK_API =
  String(readViteEnv('VITE_USE_MOCK_API', 'true')).toLowerCase() !== 'false';

export class ApiError extends Error {
  constructor(
    message,
    {
      status = null,
      errorCode = 'api_error',
      details = null,
      isNetworkError = false,
      isTimeout = false,
    } = {}
  ) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.errorCode = errorCode;
    this.details = details;
    this.isNetworkError = isNetworkError;
    this.isTimeout = isTimeout;
  }
}

export function buildApiUrl(path, params = null, baseUrl = API_BASE_URL) {
  const cleanBase = normalizeBaseUrl(baseUrl);
  const cleanPath = path.startsWith('/') ? path : `/${path}`;
  const url = new URL(`${cleanBase}${cleanPath}`);

  if (params && typeof params === 'object') {
    Object.entries(params).forEach(([key, value]) => {
      if (value !== undefined && value !== null && value !== '') {
        url.searchParams.set(key, String(value));
      }
    });
  }
  return url.toString();
}

function parseErrorPayload(payload, status) {
  if (payload && typeof payload === 'object') {
    return {
      errorCode: payload.error_code || `http_${status}`,
      message: payload.message || payload.detail || `Request failed with status ${status}.`,
      details: Array.isArray(payload.details) ? payload.details : null,
    };
  }
  return {
    errorCode: `http_${status}`,
    message: `Request failed with status ${status}.`,
    details: null,
  };
}

export function toApiError(error) {
  if (error instanceof ApiError) return error;
  return new ApiError(error?.message || 'An unexpected error occurred.', {
    errorCode: 'unexpected_error',
  });
}

/**
 * Execute an HTTP request against the CivicAI API with timeout and structured error mapping.
 */
export async function apiRequest(
  path,
  {
    method = 'GET',
    body = undefined,
    params = null,
    headers = {},
    timeoutMs = DEFAULT_TIMEOUT_MS,
    signal = undefined,
    baseUrl = API_BASE_URL,
    fetchImpl = undefined,
  } = {}
) {
  const fetcher = fetchImpl || globalThis.fetch;
  if (typeof fetcher !== 'function') {
    throw new ApiError('Fetch API is not available in this environment.', {
      errorCode: 'fetch_unavailable',
    });
  }

  const controller = new AbortController();
  let timedOut = false;

  const onExternalAbort = () => controller.abort();
  if (signal) {
    if (signal.aborted) {
      controller.abort();
    } else {
      signal.addEventListener('abort', onExternalAbort, { once: true });
    }
  }

  const timeoutId =
    timeoutMs > 0
      ? setTimeout(() => {
          timedOut = true;
          controller.abort();
        }, timeoutMs)
      : null;

  const requestHeaders = {
    Accept: 'application/json',
    ...headers,
  };
  let requestBody;
  if (body !== undefined) {
    requestHeaders['Content-Type'] = 'application/json';
    requestBody = JSON.stringify(body);
  }

  try {
    const response = await fetcher(buildApiUrl(path, params, baseUrl), {
      method,
      headers: requestHeaders,
      body: requestBody,
      signal: controller.signal,
    });

    if (response.status === 204) {
      return null;
    }

    const contentType = response.headers?.get?.('content-type') || '';
    const isJson = contentType.includes('application/json');
    let payload = null;
    if (isJson) {
      try {
        payload = await response.json();
      } catch {
        payload = null;
      }
    }

    if (!response.ok) {
      const parsed = parseErrorPayload(payload, response.status);
      throw new ApiError(parsed.message, {
        status: response.status,
        errorCode: parsed.errorCode,
        details: parsed.details,
      });
    }

    return payload;
  } catch (err) {
    if (err instanceof ApiError) {
      throw err;
    }
    if (err?.name === 'AbortError') {
      if (timedOut) {
        throw new ApiError(`Request timed out after ${timeoutMs}ms.`, {
          errorCode: 'timeout',
          isTimeout: true,
        });
      }
      throw new ApiError('Request was cancelled.', {
        errorCode: 'aborted',
      });
    }
    throw new ApiError(
      'Unable to reach the CivicAI backend API. Confirm the FastAPI server is running and CORS is configured.',
      {
        errorCode: 'network_error',
        isNetworkError: true,
      }
    );
  } finally {
    if (timeoutId !== null) clearTimeout(timeoutId);
    if (signal) signal.removeEventListener('abort', onExternalAbort);
  }
}

export const apiClient = {
  get: (path, options = {}) => apiRequest(path, { ...options, method: 'GET' }),
  post: (path, body, options = {}) => apiRequest(path, { ...options, method: 'POST', body }),
  put: (path, body, options = {}) => apiRequest(path, { ...options, method: 'PUT', body }),
  patch: (path, body, options = {}) => apiRequest(path, { ...options, method: 'PATCH', body }),
  delete: (path, options = {}) => apiRequest(path, { ...options, method: 'DELETE' }),
};
