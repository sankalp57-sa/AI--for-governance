/**
 * Domain service functions for CivicAI complaints and backend health.
 *
 * Defaults to synthetic mock mode (`VITE_USE_MOCK_API !== "false"`) so existing
 * dashboard, complaints, and review flows work identically without a running server.
 *
 * Currently implemented on FastAPI (`api/main.py`):
 * - GET  /health
 * - POST /complaints/classify
 *
 * Planned future FastAPI endpoints (wired here for seamless migration):
 * - POST /complaints
 * - GET  /complaints
 * - GET  /complaints/{complaint_id}
 */

import { APP_VERSION, COMPLAINTS_QUEUE } from '../data/mockDashboardData.js';
import { ApiError, USE_MOCK_API, apiClient } from './api.js';

function resolveUseMock(options) {
  return typeof options?.useMock === 'boolean' ? options.useMock : USE_MOCK_API;
}

function validateClassifyInput({ complaintText, threshold = 0.55, marginThreshold = 0.1 }) {
  const text = String(complaintText ?? '');
  if (!text.trim()) {
    throw new ApiError('Complaint text must contain non-whitespace characters.', {
      status: 422,
      errorCode: 'validation_error',
      details: [{ loc: ['body', 'complaint_text'], msg: 'Must not be empty.' }],
    });
  }
  if (text.length > 5000) {
    throw new ApiError('Complaint text exceeds the 5000-character limit.', {
      status: 422,
      errorCode: 'validation_error',
      details: [{ loc: ['body', 'complaint_text'], msg: 'Maximum length is 5000 characters.' }],
    });
  }
  if (typeof threshold !== 'number' || Number.isNaN(threshold) || threshold < 0 || threshold > 1) {
    throw new ApiError('Threshold must be a number between 0.0 and 1.0.', {
      status: 422,
      errorCode: 'validation_error',
      details: [{ loc: ['body', 'threshold'], msg: 'Expected value in [0, 1].' }],
    });
  }
  if (
    typeof marginThreshold !== 'number' ||
    Number.isNaN(marginThreshold) ||
    marginThreshold < 0 ||
    marginThreshold > 1
  ) {
    throw new ApiError('Margin threshold must be a number between 0.0 and 1.0.', {
      status: 422,
      errorCode: 'validation_error',
      details: [{ loc: ['body', 'margin_threshold'], msg: 'Expected value in [0, 1].' }],
    });
  }
  return { text, threshold, marginThreshold };
}

/**
 * Check FastAPI routing service health (`GET /health`).
 */
export async function checkHealth(options = {}) {
  if (resolveUseMock(options)) {
    return {
      status: 'ok',
      service: 'civicai-routing-api (mock)',
      app_version: APP_VERSION,
      model_loaded: true,
      model_version: `${APP_VERSION}-hybrid-tfidf-logreg`,
      dataset_file: 'synthetic_grievance_dataset_v0_7.csv',
      data_classification: 'synthetic_demo',
      detail: 'Mock mode enabled; no live backend request was sent.',
      source: 'mock',
    };
  }
  return apiClient.get('/health', options);
}

/**
 * Classify a complaint using `POST /complaints/classify`.
 * Request payload matches Pydantic `ClassifyComplaintRequest` in `api/schemas.py`.
 */
export async function classifyComplaint(input, options = {}) {
  const { text, threshold, marginThreshold } = validateClassifyInput(input || {});
  const sourceChannel = input?.sourceChannel ? String(input.sourceChannel).trim() : null;

  if (resolveUseMock(options)) {
    const normalized = text.trim().toLowerCase();
    const matched = COMPLAINTS_QUEUE.find(
      (item) => item.summary.toLowerCase() === normalized
    );
    const label = matched ? matched.department.toLowerCase().replace(/\s+/g, '_') : 'needs_review';
    const score = matched ? Number(matched.mlScoreUncalibrated) : 0.2;
    return {
      app_version: APP_VERSION,
      model_version: `${APP_VERSION}-hybrid-tfidf-logreg`,
      data_classification: 'synthetic_demo',
      source_channel: sourceChannel,
      suggested_label: label,
      score,
      score_is_calibrated: false,
      review_required: true,
      reason_codes: ['mock_mode_demo_response'],
      policy_note: 'Mock demo response only. Connect the FastAPI server for live classification.',
      source: 'mock',
    };
  }

  const payload = {
    complaint_text: text,
    threshold,
    margin_threshold: marginThreshold,
  };
  if (sourceChannel) {
    payload.source_channel = sourceChannel;
  }

  return apiClient.post('/complaints/classify', payload, options);
}

/**
 * Submit a new citizen complaint (`POST /complaints` — planned future backend endpoint).
 */
export async function submitComplaint(input, options = {}) {
  const text = String(input?.complaintText ?? '').trim();
  if (!text) {
    throw new ApiError('Complaint text is required before submitting.', {
      status: 422,
      errorCode: 'validation_error',
      details: [{ loc: ['body', 'complaint_text'], msg: 'Must not be empty.' }],
    });
  }

  const payload = {
    complaint_text: text,
    source_channel: input?.sourceChannel || 'Portal',
    language: input?.language || 'English',
    priority: input?.priority || 'Medium',
  };

  if (resolveUseMock(options)) {
    return {
      id: `SYN-DEMO-${Date.now().toString().slice(-4)}`,
      status: 'Needs Review',
      ...payload,
      persisted: false,
      data_classification: 'synthetic_demo',
      source: 'mock',
      note: 'Mock submission only; no backend database write occurred.',
    };
  }

  return apiClient.post('/complaints', payload, options);
}

/**
 * Retrieve complaints with optional search/filter/pagination (`GET /complaints` — planned endpoint).
 */
export async function getComplaints(filters = {}, options = {}) {
  const {
    search = '',
    department = 'All',
    status = 'All',
    priority = 'All',
    page = 1,
    pageSize = 5,
  } = filters;

  if (resolveUseMock(options)) {
    const q = search.trim().toLowerCase();
    const filtered = COMPLAINTS_QUEUE.filter((item) => {
      if (department !== 'All' && item.department !== department) return false;
      if (status !== 'All' && item.status !== status) return false;
      if (priority !== 'All' && item.priority !== priority) return false;
      if (!q) return true;
      return (
        item.id.toLowerCase().includes(q) ||
        item.summary.toLowerCase().includes(q) ||
        item.department.toLowerCase().includes(q) ||
        item.language.toLowerCase().includes(q)
      );
    });
    const safePage = Math.max(1, Number(page) || 1);
    const safeSize = Math.max(1, Number(pageSize) || 5);
    const start = (safePage - 1) * safeSize;
    return {
      items: filtered.slice(start, start + safeSize),
      total: filtered.length,
      page: safePage,
      page_size: safeSize,
      data_classification: 'synthetic_demo',
      source: 'mock',
    };
  }

  return apiClient.get('/complaints', {
    ...options,
    params: {
      search: search.trim() || undefined,
      department: department !== 'All' ? department : undefined,
      status: status !== 'All' ? status : undefined,
      priority: priority !== 'All' ? priority : undefined,
      page,
      page_size: pageSize,
    },
  });
}

/**
 * Retrieve a single complaint by ID (`GET /complaints/{id}` — planned endpoint).
 */
export async function getComplaintById(complaintId, options = {}) {
  const cleanId = String(complaintId || '').trim();
  if (!cleanId) {
    throw new ApiError('Complaint ID is required.', {
      status: 422,
      errorCode: 'validation_error',
    });
  }

  if (resolveUseMock(options)) {
    const found = COMPLAINTS_QUEUE.find((item) => item.id === cleanId);
    if (!found) {
      throw new ApiError(`Complaint "${cleanId}" was not found in synthetic demo data.`, {
        status: 404,
        errorCode: 'not_found',
      });
    }
    return {
      ...found,
      data_classification: 'synthetic_demo',
      source: 'mock',
    };
  }

  return apiClient.get(`/complaints/${encodeURIComponent(cleanId)}`, options);
}
