import test from 'node:test';
import assert from 'node:assert/strict';
import { ApiError, apiRequest, buildApiUrl, normalizeBaseUrl } from '../src/services/api.js';
import {
  checkHealth,
  classifyComplaint,
  getComplaintById,
  getComplaints,
  submitComplaint,
} from '../src/services/complaintService.js';

function jsonResponse(body, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: { get: (k) => (k.toLowerCase() === 'content-type' ? 'application/json' : null) },
    json: async () => body,
  };
}

test('normalizeBaseUrl and buildApiUrl handle trailing slashes and query params', () => {
  assert.equal(normalizeBaseUrl('http://127.0.0.1:8000///'), 'http://127.0.0.1:8000');
  const url = buildApiUrl('/complaints', { search: 'water', department: 'All', page: 2, empty: '' }, 'http://127.0.0.1:8000/');
  assert.equal(url, 'http://127.0.0.1:8000/complaints?search=water&department=All&page=2');
});

test('apiRequest maps FastAPI error payloads and network failures to ApiError', async () => {
  await assert.rejects(
    () =>
      apiRequest('/complaints/classify', {
        method: 'POST',
        body: { complaint_text: '   ' },
        fetchImpl: async () =>
          jsonResponse(
            {
              error_code: 'validation_error',
              message: 'Invalid request payload.',
              details: [{ loc: ['body', 'complaint_text'], msg: 'blank' }],
            },
            422
          ),
      }),
    (err) =>
      err instanceof ApiError &&
      err.status === 422 &&
      err.errorCode === 'validation_error' &&
      err.details?.length === 1
  );

  await assert.rejects(
    () =>
      apiRequest('/health', {
        fetchImpl: async () => {
          throw new TypeError('Failed to fetch');
        },
      }),
    (err) => err instanceof ApiError && err.isNetworkError === true && err.errorCode === 'network_error'
  );
});

test('apiRequest triggers timeout ApiError when request exceeds timeoutMs', async () => {
  await assert.rejects(
    () =>
      apiRequest('/health', {
        timeoutMs: 25,
        fetchImpl: (_url, { signal }) =>
          new Promise((_resolve, reject) => {
            signal.addEventListener('abort', () => {
              const abortErr = new Error('aborted');
              abortErr.name = 'AbortError';
              reject(abortErr);
            });
          }),
      }),
    (err) => err instanceof ApiError && err.isTimeout === true && err.errorCode === 'timeout'
  );
});

test('complaintService sends FastAPI-aligned payloads in live mode', async () => {
  const captured = [];
  const mockFetch = async (url, init) => {
    captured.push({ url, method: init.method, body: init.body ? JSON.parse(init.body) : null });
    if (url.endsWith('/health')) {
      return jsonResponse({ status: 'ok', model_loaded: true });
    }
    if (url.endsWith('/complaints/classify')) {
      return jsonResponse({ suggested_label: 'water_supply', score: 0.25, score_is_calibrated: false });
    }
    return jsonResponse({ items: [], total: 0 });
  };

  const health = await checkHealth({ useMock: false, fetchImpl: mockFetch, baseUrl: 'http://localhost:8000' });
  assert.equal(health.status, 'ok');

  const cls = await classifyComplaint(
    { complaintText: 'No water supply', threshold: 0.5, marginThreshold: 0.08, sourceChannel: 'Phone' },
    { useMock: false, fetchImpl: mockFetch, baseUrl: 'http://localhost:8000' }
  );
  assert.equal(cls.suggested_label, 'water_supply');
  assert.deepEqual(captured[1].body, {
    complaint_text: 'No water supply',
    threshold: 0.5,
    margin_threshold: 0.08,
    source_channel: 'Phone',
  });

  await getComplaints(
    { search: 'pothole', department: 'Roads', status: 'All', page: 1, pageSize: 10 },
    { useMock: false, fetchImpl: mockFetch, baseUrl: 'http://localhost:8000' }
  );
  assert.equal(
    captured[2].url,
    'http://localhost:8000/complaints?search=pothole&department=Roads&page=1&page_size=10'
  );
});

test('complaintService validates input and preserves mock-data mode', async () => {
  await assert.rejects(
    () => classifyComplaint({ complaintText: '   ' }),
    (err) => err instanceof ApiError && err.status === 422 && err.errorCode === 'validation_error'
  );
  await assert.rejects(
    () => classifyComplaint({ complaintText: 'No water', threshold: 1.5 }),
    (err) => err instanceof ApiError && err.status === 422
  );

  const mockHealth = await checkHealth({ useMock: true });
  assert.equal(mockHealth.source, 'mock');

  const mockList = await getComplaints({ department: 'Roads', page: 1, pageSize: 5 }, { useMock: true });
  assert.ok(mockList.total > 0);
  assert.ok(mockList.items.every((item) => item.department === 'Roads'));

  const found = await getComplaintById('SYN-019', { useMock: true });
  assert.equal(found.id, 'SYN-019');

  await assert.rejects(
    () => getComplaintById('MISSING-999', { useMock: true }),
    (err) => err instanceof ApiError && err.status === 404
  );

  const submitted = await submitComplaint({ complaintText: 'Streetlight broken' }, { useMock: true });
  assert.equal(submitted.persisted, false);
  assert.equal(submitted.source, 'mock');
});
