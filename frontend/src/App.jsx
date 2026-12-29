import React, { useState } from 'react';
import ApiHealthStatus from './components/ApiHealthStatus';
import ComplaintClassifyPage from './components/ComplaintClassifyPage';
import ComplaintTrendsCard from './components/ComplaintTrendsCard';
import ComplaintsPage from './components/ComplaintsPage';
import DepartmentDistributionCard from './components/DepartmentDistributionCard';
import HumanReviewPage from './components/HumanReviewPage';
import KpiOverviewStrip from './components/KpiOverviewStrip';
import RecentComplaintsCard from './components/RecentComplaintsCard';
import SecondaryViewPlaceholder from './components/SecondaryViewPlaceholder';
import Sidebar from './components/Sidebar';
import TopNav from './components/TopNav';
import { NAV_ITEMS } from './data/mockDashboardData';
import { useApiHealth } from './hooks/useApiHealth';

export default function App() {
  const [activeRoute, setActiveRoute] = useState('dashboard');
  const [searchQuery, setSearchQuery] = useState('');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const apiHealth = useApiHealth();

  const activeItem = NAV_ITEMS.find((item) => item.id === activeRoute) || NAV_ITEMS[0];

  return (
    <div className="flex min-h-screen bg-[#F4F6FA] text-slate-900">
      <Sidebar
        activeId={activeRoute}
        onSelect={setActiveRoute}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <TopNav
          title={activeItem.pageTitle}
          searchQuery={searchQuery}
          onSearchChange={setSearchQuery}
          onOpenMobileMenu={() => setMobileMenuOpen(true)}
          onOpenSettings={() => setActiveRoute('settings')}
        />

        <main className="mx-auto w-full max-w-[1440px] flex-1 p-4 sm:p-6">
          {activeRoute === 'dashboard' ? (
            <div className="space-y-5">
              <ApiHealthStatus health={apiHealth} onRetry={apiHealth.retry} />
              <KpiOverviewStrip />
              <ComplaintTrendsCard />
              <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
                <div className="lg:col-span-7">
                  <RecentComplaintsCard searchQuery={searchQuery} />
                </div>
                <div className="lg:col-span-5">
                  <DepartmentDistributionCard />
                </div>
              </div>
              <footer className="flex flex-wrap items-center justify-between gap-2 pt-1 text-[11px] text-slate-400">
                <span>
                  CivicAI v0.9-dev · Human-in-the-loop governance operations interface (Demo data only)
                </span>
                <span>
                  ML scores are uncalibrated; staff confirmation is mandatory for every final route.
                </span>
              </footer>
            </div>
          ) : activeRoute === 'live-monitoring' ? (
            <ComplaintClassifyPage
              apiHealth={apiHealth}
              onBackToDashboard={() => setActiveRoute('dashboard')}
            />
          ) : activeRoute === 'complaints' ? (
            <ComplaintsPage searchQuery={searchQuery} onSearchChange={setSearchQuery} />
          ) : activeRoute === 'human-review' ? (
            <HumanReviewPage searchQuery={searchQuery} onSearchChange={setSearchQuery} />
          ) : (
            <SecondaryViewPlaceholder
              activeItem={activeItem}
              onBackToDashboard={() => setActiveRoute('dashboard')}
            />
          )}
        </main>
      </div>
    </div>
  );
}
