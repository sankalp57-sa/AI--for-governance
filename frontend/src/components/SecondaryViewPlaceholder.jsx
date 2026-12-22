import React, { useState } from 'react';
import { ArrowRight, Info, ShieldCheck } from 'lucide-react';

export default function SecondaryViewPlaceholder({ activeItem, onBackToDashboard }) {
  const [subTab, setSubTab] = useState('intake');

  if (activeItem.id === 'live-monitoring') {
    return (
      <div className="rounded-2xl border border-[#E5E9F2] bg-white p-6 shadow-[0_1px_3px_rgba(15,23,42,0.04)]">
        {/* Clean underlined tabs inspired by the second GIS reference screenshot */}
        <div className="mb-6 flex gap-6 border-b border-slate-200 text-sm">
          {[
            { id: 'intake', label: 'Create / Triage Complaint' },
            { id: 'status', label: 'Check Status' },
            { id: 'rules', label: 'Routing Policy Info' },
          ].map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setSubTab(tab.id)}
              className={`border-b-2 pb-3 font-medium transition-colors ${
                subTab === tab.id
                  ? 'border-[#0041A8] text-slate-900'
                  : 'border-transparent text-slate-400 hover:text-slate-600'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <div className="rounded-xl border border-blue-100 bg-blue-50/60 p-4 text-xs text-slate-700">
          <div className="flex items-start gap-2.5">
            <Info className="mt-0.5 h-4 w-4 shrink-0 text-[#0041A8]" />
            <div>
              <p className="font-semibold text-slate-900">
                UI Preview Only — Backend APIs Not Connected Yet
              </p>
              <p className="mt-1 leading-relaxed text-slate-600">
                This route follows the CivicAI governance layout. Live ML routing, audit logging,
                and evaluation currently run in the untouched Streamlit console (<code>app.py</code>).
              </p>
            </div>
          </div>
        </div>

        <div className="mt-6 flex items-center justify-between">
          <span className="text-xs text-slate-500">Active tab: {subTab}</span>
          <button
            type="button"
            onClick={onBackToDashboard}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[#0041A8] px-4 py-2 text-xs font-semibold text-white hover:bg-[#0A4FBE]"
          >
            Back to Dashboard
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="rounded-2xl border border-[#E5E9F2] bg-white p-6 shadow-[0_1px_3px_rgba(15,23,42,0.04)]">
      <div className="flex items-start gap-3">
        <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-blue-200 bg-blue-50 text-[#0041A8]">
          <ShieldCheck className="h-5 w-5" />
        </div>
        <div>
          <h2 className="text-base font-semibold text-slate-900">{activeItem.pageTitle}</h2>
          <p className="mt-1 text-xs text-slate-500">
            Dashboard-first v0.9-dev frontend milestone. Dedicated {activeItem.label} views will
            connect once backend APIs are introduced in a later step.
          </p>
        </div>
      </div>
      <div className="mt-5">
        <button
          type="button"
          onClick={onBackToDashboard}
          className="inline-flex items-center gap-1.5 rounded-lg bg-[#0041A8] px-4 py-2 text-xs font-semibold text-white hover:bg-[#0A4FBE]"
        >
          Return to Dashboard
          <ArrowRight className="h-3.5 w-3.5" />
        </button>
      </div>
    </div>
  );
}
