import React, { useState } from 'react';
import { Bell, Menu, Search, Settings, ShieldAlert, UserCircle2 } from 'lucide-react';
import { DEMO_NOTIFICATIONS } from '../data/mockDashboardData';

export default function TopNav({
  title,
  searchQuery,
  onSearchChange,
  onOpenMobileMenu,
  onOpenSettings,
}) {
  const [notifOpen, setNotifOpen] = useState(false);

  return (
    <header className="sticky top-0 z-30 flex h-16 items-center justify-between border-b border-[#E5E9F2] bg-white px-4 sm:px-6">
      {/* Left: hamburger + page title */}
      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={onOpenMobileMenu}
          className="rounded-lg p-1.5 text-slate-600 hover:bg-slate-100 lg:hidden"
          aria-label="Open navigation menu"
        >
          <Menu className="h-5 w-5" />
        </button>
        <div className="hidden rounded-lg p-1.5 text-slate-500 lg:block" aria-hidden="true">
          <Menu className="h-[18px] w-[18px]" />
        </div>
        <div className="flex items-center gap-2.5">
          <h1 className="text-[17px] font-semibold tracking-tight text-slate-900">{title}</h1>
          <span className="hidden rounded-full border border-blue-200 bg-blue-50 px-2 py-0.5 text-[10.5px] font-medium text-[#0041A8] sm:inline-flex">
            Synthetic Demo
          </span>
        </div>
      </div>

      {/* Center: compact soft-grey search input */}
      <div className="mx-3 hidden max-w-md flex-1 md:block">
        <div className="relative">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            type="search"
            value={searchQuery}
            onChange={(e) => onSearchChange(e.target.value)}
            placeholder="Search complaints, IDs, or departments..."
            className="h-9 w-full rounded-lg border border-transparent bg-[#F1F4F9] pl-9 pr-3 text-[13px] text-slate-800 placeholder:text-slate-400 focus:border-[#0041A8]/30 focus:bg-white focus:outline-none focus:ring-2 focus:ring-[#0041A8]/10"
          />
        </div>
      </div>

      {/* Right: notifications, settings, operator profile */}
      <div className="flex items-center gap-2 sm:gap-3">
        <div className="relative">
          <button
            type="button"
            onClick={() => setNotifOpen((prev) => !prev)}
            className="relative rounded-lg p-2 text-slate-600 transition-colors hover:bg-slate-100"
            aria-label="Notifications"
          >
            <Bell className="h-[19px] w-[19px]" strokeWidth={1.8} />
            <span className="absolute right-1 top-1 flex h-4 min-w-[16px] items-center justify-center rounded-full bg-amber-400 px-1 text-[10px] font-bold text-slate-900">
              {DEMO_NOTIFICATIONS.length}
            </span>
          </button>

          {notifOpen && (
            <div className="absolute right-0 mt-2 w-80 rounded-xl border border-[#E5E9F2] bg-white p-3 shadow-lg">
              <div className="mb-2 flex items-center justify-between border-b border-slate-100 pb-2">
                <span className="text-xs font-semibold text-slate-800">
                  Triage Alerts (Demo)
                </span>
                <span className="text-[11px] text-slate-400">Synthetic</span>
              </div>
              <ul className="space-y-2">
                {DEMO_NOTIFICATIONS.map((item) => (
                  <li
                    key={item.id}
                    className="flex items-start gap-2 rounded-lg bg-slate-50/80 p-2 text-xs"
                  >
                    <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#0041A8]" />
                    <div>
                      <p className="font-medium text-slate-700">{item.title}</p>
                      <p className="text-[11px] text-slate-400">{item.time}</p>
                    </div>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>

        <button
          type="button"
          onClick={onOpenSettings}
          className="rounded-lg p-2 text-slate-600 transition-colors hover:bg-slate-100"
          aria-label="Open settings"
        >
          <Settings className="h-[19px] w-[19px]" strokeWidth={1.8} />
        </button>

        <div className="ml-1 flex items-center gap-2.5 border-l border-slate-200 pl-3">
          <div className="flex h-8 w-8 items-center justify-center rounded-full bg-blue-50 text-[#0041A8] ring-1 ring-blue-200">
            <UserCircle2 className="h-5 w-5" strokeWidth={1.8} />
          </div>
          <div className="hidden text-left leading-tight sm:block">
            <p className="text-[12.5px] font-semibold text-slate-800">Demo Operator</p>
            <p className="text-[11px] text-slate-500">Review Admin</p>
          </div>
        </div>
      </div>
    </header>
  );
}
