"use client";

import React, { useMemo, useState } from "react";
import { ArrowLeftRight, Loader2, Search, ShieldCheck, UserCheck } from "lucide-react";
import { ApplicantCase } from "@/data/mockApplicants";

interface DashboardLayoutProps {
  cases: ApplicantCase[];
  selectedCase: ApplicantCase;
  inferenceMode: "live" | "fallback";
  loadingCase: boolean;
  onSelectCaseId: (skId: string) => void;
  onSwitchRole: () => void;
  leftColumn: React.ReactNode;
  rightColumn: React.ReactNode;
}

export function DashboardLayout({
  cases,
  selectedCase,
  inferenceMode,
  loadingCase,
  onSelectCaseId,
  onSwitchRole,
  leftColumn,
  rightColumn,
}: DashboardLayoutProps) {
  const [query, setQuery] = useState("");
  const [dropdownOpen, setDropdownOpen] = useState(false);

  const filteredCases = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return cases;
    return cases.filter(
      (c) =>
        c.id.toLowerCase().includes(q) ||
        c.name.toLowerCase().includes(q)
    );
  }, [cases, query]);

  const handleChoose = (id: string) => {
    onSelectCaseId(id);
    setQuery("");
    setDropdownOpen(false);
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = query.trim();
    if (!trimmed) return;
    const normalized = trimmed.toUpperCase().startsWith("SK_ID_")
      ? trimmed.toUpperCase()
      : `SK_ID_${trimmed}`;
    handleChoose(normalized);
  };

  return (
    <div
      className="min-h-screen bg-[#080B11] text-white relative overflow-x-hidden"
      style={{
        backgroundImage:
          "radial-gradient(circle at 12% 4%, rgba(24, 49, 83, 0.25) 0%, transparent 45%)",
      }}
    >
      {/* Minimalist Top Navigation */}
      <header className="sticky top-0 z-30 border-b border-white/[0.06] bg-[#080B11]/80 backdrop-blur-xl">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 lg:px-8 h-20 flex items-center justify-between gap-4">
          {/* App Branding + Live Engine / Inference Status */}
          <div className="flex items-center gap-3.5 shrink-0">
            <div className="h-10 w-10 rounded-2xl bg-[#121620] border border-white/10 flex items-center justify-center shadow-inner">
              <ShieldCheck className="w-5 h-5 text-white" />
            </div>
            <div>
              <div className="flex items-center gap-2.5 flex-wrap">
                <span className="text-base sm:text-lg font-semibold tracking-tight text-white">
                  Aegis Risk
                </span>
                <span className="hidden sm:inline-flex items-center gap-1.5 rounded-full bg-emerald-500/10 border border-emerald-500/20 px-2.5 py-0.5 text-[11px] font-medium text-emerald-400">
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" />
                  GNN Engine v2.4 Live
                </span>
                <span
                  className={`hidden md:inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${
                    inferenceMode === "live"
                      ? "bg-sky-500/10 text-sky-300 border-sky-500/20"
                      : "bg-amber-500/10 text-amber-300 border-amber-500/20"
                  }`}
                >
                  <span
                    className={`h-1.5 w-1.5 rounded-full ${
                      inferenceMode === "live" ? "bg-sky-400" : "bg-amber-400"
                    }`}
                  />
                  {inferenceMode === "live" ? "Live Inference" : "Demo Fallback"}
                </span>
              </div>
              <p className="text-xs text-[#525C6C] hidden md:block">
                Explainable Credit Risk &amp; Regulatory Compliance
              </p>
            </div>
          </div>

          {/* Case Search Bar */}
          <form onSubmit={handleSubmit} className="relative flex-1 max-w-md">
            <div className="relative flex items-center">
              <Search className="w-4 h-4 text-[#8A94A6] absolute left-4 pointer-events-none" />
              <input
                type="text"
                value={query}
                onFocus={() => setDropdownOpen(true)}
                onBlur={() => setTimeout(() => setDropdownOpen(false), 160)}
                onChange={(e) => {
                  setQuery(e.target.value);
                  setDropdownOpen(true);
                }}
                placeholder="Search Applicant ID (e.g., SK_ID_100002)..."
                aria-label="Search Applicant ID"
                className="w-full rounded-full bg-[#121620] border border-white/10 pl-11 pr-10 py-2.5 text-sm text-white placeholder-[#525C6C] focus:outline-none focus:border-white/25 transition-colors"
              />
              {loadingCase && (
                <Loader2 className="w-4 h-4 text-[#8A94A6] animate-spin absolute right-4" />
              )}
            </div>

            {dropdownOpen && (
              <div className="absolute left-0 right-0 mt-2 rounded-2xl bg-[#151A24] border border-white/10 shadow-2xl overflow-hidden z-40">
                <div className="px-4 py-2 text-[11px] font-medium uppercase tracking-wider text-[#525C6C] border-b border-white/[0.06]">
                  Underwriting Queue · Press Enter to Query Backend
                </div>
                {filteredCases.map((item) => {
                  const isActive = item.id === selectedCase.id;
                  const pillColor =
                    item.riskTier === "HIGH"
                      ? "bg-red-500/10 text-red-400 border-red-500/20"
                      : item.riskTier === "MODERATE"
                      ? "bg-amber-500/10 text-amber-400 border-amber-500/20"
                      : "bg-emerald-500/10 text-emerald-400 border-emerald-500/20";

                  return (
                    <button
                      key={item.id}
                      type="button"
                      onMouseDown={() => handleChoose(item.id)}
                      className={`w-full px-4 py-3 flex items-center justify-between text-left transition-colors ${
                        isActive ? "bg-white/[0.07]" : "hover:bg-white/[0.04]"
                      }`}
                    >
                      <div>
                        <div className="text-sm font-medium text-white font-mono">
                          {item.id}
                        </div>
                        <div className="text-xs text-[#8A94A6]">{item.name}</div>
                      </div>
                      <span
                        className={`text-xs font-mono font-semibold px-2.5 py-1 rounded-full border ${pillColor}`}
                      >
                        {item.defaultProbability.toFixed(1)}%
                      </span>
                    </button>
                  );
                })}
              </div>
            )}
          </form>

          {/* Underwriter Profile + Switch Role Pill */}
          <div className="flex items-center gap-2.5 shrink-0">
            <div className="hidden md:flex items-center gap-2.5 rounded-full bg-[#121620] border border-white/[0.07] pl-2.5 pr-4 py-1.5">
              <div className="h-7 w-7 rounded-full bg-[#1F2633] flex items-center justify-center text-xs font-semibold text-white">
                <UserCheck className="w-3.5 h-3.5 text-[#8A94A6]" />
              </div>
              <div className="leading-tight">
                <div className="text-xs font-medium text-white">Aarush Garg</div>
                <div className="text-[11px] text-[#525C6C]">Senior Underwriter</div>
              </div>
            </div>

            <button
              type="button"
              onClick={onSwitchRole}
              className="bg-[#1F2633] text-white hover:bg-[#2A3445] rounded-full py-2.5 px-4 border border-white/5 text-xs font-medium inline-flex items-center gap-2 transition-colors"
            >
              <ArrowLeftRight className="w-3.5 h-3.5 text-[#8A94A6]" />
              <span className="hidden sm:inline">Switch Role / Sign Out</span>
              <span className="sm:hidden">Switch</span>
            </button>
          </div>
        </div>
      </header>

      {/* Main 2-Column Content */}
      <main className="max-w-[1440px] mx-auto px-4 sm:px-6 lg:px-8 py-6 lg:py-8">
        {/* Active Queue Pills */}
        <div className="flex flex-wrap items-center justify-between gap-3 mb-6">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-xs text-[#525C6C] mr-1">Active Queue:</span>
            {cases.map((item) => {
              const active = item.id === selectedCase.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => onSelectCaseId(item.id)}
                  className={`rounded-full px-3.5 py-1.5 text-xs font-mono transition-all duration-150 border ${
                    active
                      ? "bg-white text-black font-semibold border-white"
                      : "bg-[#121620] text-[#8A94A6] border-white/[0.07] hover:bg-[#1F2633] hover:text-white"
                  }`}
                >
                  {item.id}
                </button>
              );
            })}
          </div>
          <div className="text-xs text-[#525C6C] font-mono">
            Model: CreditGAT-2L · 4 Heads · Focal Loss
          </div>
        </div>

        {/* 60% / 40% Responsive Grid */}
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <section className="lg:col-span-7 space-y-6">{leftColumn}</section>
          <aside className="lg:col-span-5 space-y-6">{rightColumn}</aside>
        </div>
      </main>
    </div>
  );
}
