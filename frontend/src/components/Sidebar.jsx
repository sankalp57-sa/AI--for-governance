import React from 'react';
import {
  BarChart3,
  BrainCircuit,
  ClipboardList,
  LayoutGrid,
  Monitor,
  ScrollText,
  Settings,
  ShieldCheck,
  UserCheck,
  X,
} from 'lucide-react';
import { APP_VERSION, NAV_ITEMS } from '../data/mockDashboardData';

const ICON_MAP = {
  LayoutGrid,
  Monitor,
  ClipboardList,
  BarChart3,
  BrainCircuit,
  UserCheck,
  ScrollText,
  Settings,
};

export default function Sidebar({ activeId, onSelect, mobileOpen, onCloseMobile }) {
  const sidebarInner = (
    <div className="flex h-full flex-col bg-[#0041A8] text-white select-none">
      {/* Municipal / CivicAI emblem header */}
      <div className="flex items-center justify-between px-5 pt-6 pb-6">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-full border border-white/30 bg-white/10 shadow-inner">
            <ShieldCheck className="h-5 w-5 text-amber-300" strokeWidth={2} />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-lg font-bold tracking-tight text-white">CivicAI</span>
              <span className="rounded bg-white/15 px-1.5 py-0.5 text-[10px] font-medium text-blue-100">
                {APP_VERSION}
              </span>
            </div>
            <p className="text-[11px] text-blue-100/80">Grievance Command</p>
          </div>
        </div>
        <button
          type="button"
          onClick={onCloseMobile}
          className="rounded-lg p-1.5 text-blue-100 hover:bg-white/10 lg:hidden"
          aria-label="Close navigation menu"
        >
          <X className="h-5 w-5" />
        </button>
      </div>

      {/* Navigation list with signature curved active tab */}
      <nav className="flex-1 space-y-1.5 pl-4 pr-0" aria-label="CivicAI main navigation">
        {NAV_ITEMS.map((item) => {
          const IconComponent = ICON_MAP[item.icon] || LayoutGrid;
          const isActive = item.id === activeId;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => {
                onSelect(item.id);
                onCloseMobile();
              }}
              className={`group flex w-full items-center gap-3 px-4 py-2.5 text-left text-[13.5px] font-medium transition-colors ${
                isActive
                  ? 'sidebar-active-tab font-semibold shadow-sm'
                  : 'mr-3 w-[calc(100%-0.75rem)] rounded-l-full text-blue-100/90 hover:bg-white/10 hover:text-white'
              }`}
            >
              <IconComponent
                className={`h-[18px] w-[18px] shrink-0 ${
                  isActive ? 'text-[#0041A8]' : 'text-blue-200 group-hover:text-white'
                }`}
                strokeWidth={1.9}
              />
              <span className="truncate">{item.label}</span>
            </button>
          );
        })}
      </nav>

      {/* Prototype / governance disclaimer footer */}
      <div className="m-4 rounded-xl border border-white/15 bg-white/10 p-3 text-[11px] leading-relaxed text-blue-100">
        <p className="font-semibold text-white">Human-in-the-Loop Mode</p>
        <p className="mt-0.5 text-blue-100/85">
          Synthetic demo data. Staff confirmation required for every final route.
        </p>
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop persistent royal-blue rail */}
      <aside className="hidden w-[236px] shrink-0 lg:block">{sidebarInner}</aside>

      {/* Mobile slide-over drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-slate-900/40 backdrop-blur-[1px]"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <aside className="relative z-10 w-[248px] max-w-[80vw] shadow-2xl">
            {sidebarInner}
          </aside>
        </div>
      )}
    </>
  );
}
