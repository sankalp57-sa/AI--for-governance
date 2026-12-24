import test from 'node:test';
import assert from 'node:assert/strict';
import {
  ACTION_CONFIRMED,
  ACTION_RETURNED,
  getInitialFinalDepartment,
  validateReviewSubmission,
} from '../src/utils/reviewValidation.js';

test('rejects confirming decision without a valid final department', () => {
  const res = validateReviewSubmission({
    complaintId: 'SYN-041',
    actionStatus: ACTION_CONFIRMED,
    finalDepartment: '',
    mlPredictedDepartment: 'Needs Review',
    reviewerId: 'demo-reviewer-1',
    reviewNote: '',
  });
  assert.equal(res.valid, false);
  assert.match(res.errors.finalDepartment, /select a final department/i);

  const invalidDept = validateReviewSubmission({
    complaintId: 'SYN-041',
    actionStatus: ACTION_CONFIRMED,
    finalDepartment: 'Unknown Dept',
    mlPredictedDepartment: 'Needs Review',
    reviewerId: 'demo-reviewer-1',
    reviewNote: 'checked',
  });
  assert.equal(invalidDept.valid, false);
  assert.match(invalidDept.errors.finalDepartment, /5 CivicAI departments/i);
});

test('requires review note when final department differs from AI suggestion', () => {
  const missingNote = validateReviewSubmission({
    complaintId: 'SYN-019',
    actionStatus: ACTION_CONFIRMED,
    finalDepartment: 'Roads',
    mlPredictedDepartment: 'Drainage',
    reviewerId: 'demo-reviewer-1',
    reviewNote: '   ',
  });
  assert.equal(missingNote.valid, false);
  assert.match(missingNote.errors.reviewNote, /review note is required/i);

  const withNote = validateReviewSubmission({
    complaintId: 'SYN-019',
    actionStatus: ACTION_CONFIRMED,
    finalDepartment: 'Roads',
    mlPredictedDepartment: 'Drainage',
    reviewerId: 'demo-reviewer-1',
    reviewNote: 'Matched sadak rule for road damage.',
  });
  assert.equal(withNote.valid, true);
  assert.equal(withNote.overrodeMl, true);
  assert.equal(withNote.effectiveDepartment, 'Roads');
});

test('allows confirmation without note when final department matches AI suggestion', () => {
  const res = validateReviewSubmission({
    complaintId: 'SYN-001',
    actionStatus: ACTION_CONFIRMED,
    finalDepartment: 'Sanitation',
    mlPredictedDepartment: 'Sanitation',
    reviewerId: 'demo-reviewer-1',
    reviewNote: '',
  });
  assert.equal(res.valid, true);
  assert.equal(res.overrodeMl, false);
});

test('prevents duplicate identical submissions and allows modified updates', () => {
  const existing = {
    complaintId: 'SYN-001',
    status: ACTION_CONFIRMED,
    finalDepartment: 'Sanitation',
    reviewerId: 'demo-reviewer-1',
    reviewNote: 'Verified waste bin issue',
  };

  const dup = validateReviewSubmission({
    complaintId: 'SYN-001',
    actionStatus: ACTION_CONFIRMED,
    finalDepartment: 'Sanitation',
    mlPredictedDepartment: 'Sanitation',
    reviewerId: 'demo-reviewer-1',
    reviewNote: ' Verified waste bin issue ',
    existingDecision: existing,
  });
  assert.equal(dup.valid, false);
  assert.match(dup.errors.duplicate, /duplicate submission prevented/i);

  const updated = validateReviewSubmission({
    complaintId: 'SYN-001',
    actionStatus: ACTION_RETURNED,
    finalDepartment: 'Sanitation',
    mlPredictedDepartment: 'Sanitation',
    reviewerId: 'demo-reviewer-1',
    reviewNote: 'Verified waste bin issue',
    existingDecision: existing,
  });
  assert.equal(updated.valid, true);
  assert.equal(updated.effectiveDepartment, 'Sanitation');
});

test('getInitialFinalDepartment requires explicit selection for Needs Review items', () => {
  assert.equal(getInitialFinalDepartment({ department: 'Roads' }), 'Roads');
  assert.equal(getInitialFinalDepartment({ department: 'Needs Review' }), '');
  assert.equal(
    getInitialFinalDepartment({ department: 'Needs Review' }, { finalDepartment: 'Needs Review' }),
    ''
  );
  assert.equal(
    getInitialFinalDepartment({ department: 'Needs Review' }, { finalDepartment: 'Drainage' }),
    'Drainage'
  );
});
