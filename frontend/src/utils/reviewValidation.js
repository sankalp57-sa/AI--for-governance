export const SELECTABLE_DEPARTMENTS = [
  'Sanitation',
  'Water Supply',
  'Roads',
  'Street Lighting',
  'Drainage',
];

export const ACTION_CONFIRMED = 'Confirmed (Demo)';
export const ACTION_RETURNED = 'Returned for Review';

/**
 * Resolve initial dropdown department for a review item.
 * Items currently tagged "Needs Review" start unselected so the reviewer must pick explicitly.
 */
export function getInitialFinalDepartment(item, existingDecision = null) {
  if (existingDecision) {
    return existingDecision.finalDepartment === 'Needs Review'
      ? ''
      : existingDecision.finalDepartment;
  }
  return SELECTABLE_DEPARTMENTS.includes(item?.department) ? item.department : '';
}

/**
 * Validate human-review form fields, override-note requirement, and duplicate submissions.
 */
export function validateReviewSubmission({
  complaintId,
  actionStatus,
  finalDepartment,
  mlPredictedDepartment,
  reviewerId,
  reviewNote,
  existingDecision = null,
}) {
  const cleanDept = String(finalDepartment || '').trim();
  const cleanReviewer = String(reviewerId || '').trim();
  const cleanNote = String(reviewNote || '').trim();
  const errors = {};

  if (actionStatus === ACTION_CONFIRMED) {
    if (!cleanDept) {
      errors.finalDepartment =
        'Please select a final department before confirming this decision.';
    } else if (!SELECTABLE_DEPARTMENTS.includes(cleanDept)) {
      errors.finalDepartment =
        'Selected final department must be one of the 5 CivicAI departments.';
    }
  } else if (actionStatus === ACTION_RETURNED) {
    if (cleanDept && !SELECTABLE_DEPARTMENTS.includes(cleanDept)) {
      errors.finalDepartment =
        'Selected department must be one of the 5 CivicAI departments or left unselected.';
    }
  } else {
    errors.actionStatus = 'Unsupported review action.';
  }

  if (!cleanReviewer) {
    errors.reviewerId =
      'Enter a demo reviewer ID (do not use real personal identifiers) before submitting.';
  }

  const effectiveDepartment =
    actionStatus === ACTION_CONFIRMED ? cleanDept : cleanDept || 'Needs Review';

  const differsFromAi =
    Boolean(cleanDept) &&
    SELECTABLE_DEPARTMENTS.includes(cleanDept) &&
    cleanDept !== mlPredictedDepartment;

  if (differsFromAi && !cleanNote) {
    errors.reviewNote = `A review note is required because "${cleanDept}" differs from the AI suggestion ("${mlPredictedDepartment}").`;
  }

  if (Object.keys(errors).length === 0 && existingDecision) {
    const isDuplicate =
      existingDecision.complaintId === complaintId &&
      existingDecision.status === actionStatus &&
      existingDecision.finalDepartment === effectiveDepartment &&
      existingDecision.reviewerId === cleanReviewer &&
      (existingDecision.reviewNote || '') === cleanNote;

    if (isDuplicate) {
      errors.duplicate = `Duplicate submission prevented: this exact decision is already recorded for ${complaintId} in this session. Change the department, note, or action to submit an update.`;
    }
  }

  return {
    valid: Object.keys(errors).length === 0,
    errors,
    effectiveDepartment,
    cleanReviewer,
    cleanNote,
    overrodeMl: differsFromAi,
  };
}
