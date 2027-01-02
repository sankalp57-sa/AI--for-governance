import test from 'node:test';
import assert from 'node:assert/strict';
import { ApiError, apiClient, apiRequest } from '../src/services/api.js';
import {
  classifyComplaint,
  getComplaintById,
  submitComplaint,
} from '../src/services/complaintService.js';
import {
  APP_VERSION,
  COMPLAINTS_QUEUE,
  COMPLAINT_TRENDS_7D,
  COMPLAINT_TRENDS_14D,
  DEPARTMENT_DISTRIBUTION,
  FEEDBACK_RATING,
  NAV_ITEMS,
  RECENT_COMPLAINTS,
  SLA_PERFORMANCE,
  STATUS_KPIS,
} from '../src/data/mockDashboardData.js';

function responseStub({ ok = true, status = 200, contentType = 'application/json', body = null, jsonThrows = false }) {
  return {
    ok,
    status,
    headers: { get: (k) => (k.toLowerCase() === 'content-type' ? contentType : null) },
    json: async () => {
      if (jsonThrows) {
        throw new SyntaxError('Unexpected end of JSON input');
      }
      return body;
    },
  };
}

test('apiRequest handles 204 No Content, non-JSON errors, corrupt JSON, external aborts, and HTTP verbs', async () => {
  const noContent = await apiRequest('/health', {
    fetchImpl: async () => responseStub({ status: 204 }),
  });
  assert.equal(noContent, null);

  const corruptJson = await apiRequest('/health', {
    fetchImpl: async () => responseStub({ status: 200, jsonThrows: true }),
  });
  assert.equal(corruptJson, null);

  await assert.rejects(
    () =>
      apiRequest('/health', {
        fetchImpl: async () =>
          responseStub({ ok: false, status: 502, contentType: 'text/html' }),
      }),
    (err) => err instanceof ApiError && err.status === 502 && err.errorCode === 'http_502'
  );

  const controller = new AbortController();
  controller.abort();
  await assert.rejects(
    () =>
      apiRequest('/health', {
        signal: controller.signal,
        fetchImpl: (_url, { signal }) =>
          new Promise((_resolve, reject) => {
            if (signal.aborted) {
              const e = new Error('aborted');
              e.name = 'AbortError';
              reject(e);
            }
          }),
      }),
    (err) =>
      err instanceof ApiError &&
      err.errorCode === 'aborted' &&
      err.isTimeout === false
  );

  const methodsSeen = [];
  const verbFetch = async (_url, init) => {
    methodsSeen.push(init.method);
    return responseStub({ body: { ok: true } });
  };
  await apiClient.get('/health', { fetchImpl: verbFetch });
  await apiClient.post('/complaints/classify', { complaint_text: 'x' }, { fetchImpl: verbFetch });
  await apiClient.put('/complaints/1', { status: 'open' }, { fetchImpl: verbFetch });
  await apiClient.patch('/complaints/1', { status: 'closed' }, { fetchImpl: verbFetch });
  await apiClient.delete('/complaints/1', { fetchImpl: verbFetch });
  assert.deepEqual(methodsSeen, ['GET', 'POST', 'PUT', 'PATCH', 'DELETE']);
});

test('complaintService covers remaining validation and live URL-encoding paths', async () => {
  await assert.rejects(
    () => classifyComplaint({ complaintText: 'a'.repeat(5001) }),
    (err) => err instanceof ApiError && err.status === 422 && err.errorCode === 'validation_error'
  );
  await assert.rejects(
    () => classifyComplaint({ complaintText: 'No water', marginThreshold: -0.2 }),
    (err) => err instanceof ApiError && err.status === 422
  );
  await assert.rejects(
    () => submitComplaint({ complaintText: '   ' }),
    (err) => err instanceof ApiError && err.status === 422
  );
  await assert.rejects(
    () => getComplaintById('   '),
    (err) => err instanceof ApiError && err.status === 422
  );

  const calls = [];
  const mockFetch = async (url, init) => {
    calls.push({ url, method: init.method, body: init.body ? JSON.parse(init.body) : null });
    return responseStub({ body: { id: 'SYN/019 A' } });
  };

  await submitComplaint(
    { complaintText: 'Broken lamp', sourceChannel: 'Phone', language: 'English', priority: 'High' },
    { useMock: false, baseUrl: 'http://127.0.0.1:8000', fetchImpl: mockFetch }
  );
  assert.equal(calls[0].url, 'http://127.0.0.1:8000/complaints');
  assert.equal(calls[0].method, 'POST');
  assert.deepEqual(calls[0].body, {
    complaint_text: 'Broken lamp',
    source_channel: 'Phone',
    language: 'English',
    priority: 'High',
  });

  await getComplaintById('SYN/019 A', {
    useMock: false,
    baseUrl: 'http://127.0.0.1:8000',
    fetchImpl: mockFetch,
  });
  assert.equal(calls[1].url, 'http://127.0.0.1:8000/complaints/SYN%2F019%20A');
});

test('dashboard mock dataset preserves internal integrity and demo-label invariants', () => {
  assert.equal(APP_VERSION, 'v0.9-dev');

  const navIds = NAV_ITEMS.map((item) => item.id);
  assert.equal(new Set(navIds).size, navIds.length);
  for (const required of ['dashboard', 'live-monitoring', 'complaints', 'human-review']) {
    assert.ok(navIds.includes(required), `Missing nav item: ${required}`);
  }

  assert.equal(STATUS_KPIS.length, 3);
  assert.ok(SLA_PERFORMANCE.percentage >= 0 && SLA_PERFORMANCE.percentage <= 100);
  assert.ok(SLA_PERFORMANCE.target >= 0 && SLA_PERFORMANCE.target <= 100);
  assert.ok(FEEDBACK_RATING.score >= 0 && FEEDBACK_RATING.score <= FEEDBACK_RATING.max);

  assert.equal(COMPLAINT_TRENDS_14D.length, 14);
  assert.equal(COMPLAINT_TRENDS_7D.length, 7);
  assert.deepEqual(COMPLAINT_TRENDS_7D, COMPLAINT_TRENDS_14D.slice(-7));

  const shareSum = DEPARTMENT_DISTRIBUTION.reduce((acc, item) => acc + item.share, 0);
  assert.equal(shareSum, 100);

  const ids = COMPLAINTS_QUEUE.map((item) => item.id);
  assert.equal(new Set(ids).size, ids.length);
  const validStatuses = new Set(['Open', 'Needs Review', 'In Progress', 'Resolved']);
  const validPriorities = new Set(['High', 'Medium', 'Low']);
  for (const row of COMPLAINTS_QUEUE) {
    assert.ok(row.summary.trim().length > 0);
    assert.ok(validStatuses.has(row.status));
    assert.ok(validPriorities.has(row.priority));
    const parsedScore = Number(row.mlScoreUncalibrated);
    assert.ok(Number.isFinite(parsedScore) && parsedScore >= 0 && parsedScore <= 1);
  }
  for (const recent of RECENT_COMPLAINTS) {
    assert.ok(ids.includes(recent.id), `Recent complaint ${recent.id} missing from queue`);
  }
});
