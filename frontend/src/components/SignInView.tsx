"use client";

import React, { useState } from "react";
import { ArrowRight, Lock, Mail, ShieldCheck, Sparkles, User, UserCheck } from "lucide-react";

export interface BorrowerSession {
  name: string;
  email: string;
  preset?: {
    annualIncome: number;
    requestedAmount: number;
    bureauScore: number;
    employmentYears: number;
    linkedNodeId: "none" | "u_812" | "u_402";
  };
}

interface SignInViewProps {
  onEnterBorrower: (session: BorrowerSession) => void;
  onEnterUnderwriter: () => void;
}

export function SignInView({
  onEnterBorrower,
  onEnterUnderwriter,
}: SignInViewProps) {
  const [activeTab, setActiveTab] = useState<"borrower" | "underwriter">("borrower");
  const [fullName, setFullName] = useState("Alex Mercer");
  const [email, setEmail] = useState("alex.mercer@example.com");
  const [passcode, setPasscode] = useState("••••••••");

  const handleBorrowerSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onEnterBorrower({
      name: fullName.trim() || "New Applicant",
      email: email.trim() || "applicant@aegisrisk.ai",
    });
  };

  const handleQuickNewApplicant = () => {
    onEnterBorrower({
      name: "Alex Mercer",
      email: "alex.mercer@example.com",
      preset: {
        annualIncome: 75000,
        requestedAmount: 28000,
        bureauScore: 710,
        employmentYears: 5,
        linkedNodeId: "none",
      },
    });
  };

  const handleQuickElena = () => {
    onEnterBorrower({
      name: "Elena Rostova",
      email: "elena.rostova@example.com",
      preset: {
        annualIncome: 72000,
        requestedAmount: 48500,
        bureauScore: 542,
        employmentYears: 2,
        linkedNodeId: "u_402",
      },
    });
  };

  return (
    <div
      className="min-h-screen bg-[#080B11] text-white flex flex-col items-center justify-center px-4 py-10 relative overflow-hidden"
      style={{
        backgroundImage:
          "radial-gradient(circle at 14% 10%, rgba(24, 49, 83, 0.28) 0%, transparent 48%)",
      }}
    >
      {/* Top Brand Header */}
      <div className="flex flex-col items-center text-center mb-8">
        <div className="h-12 w-12 rounded-2xl bg-[#121620] border border-white/10 flex items-center justify-center shadow-2xl mb-4">
          <ShieldCheck className="w-6 h-6 text-white" />
        </div>
        <div className="flex items-center gap-2.5 mb-2">
          <h1 className="text-2xl font-semibold tracking-tight text-white">
            Aegis Risk
          </h1>
          <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-500/10 border border-emerald-500/20 px-2.5 py-0.5 text-[11px] font-medium text-emerald-400">
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 animate-pulse" />
            GNN Engine v2.4 Live
          </span>
        </div>
        <p className="text-sm text-[#8A94A6] max-w-md">
          Explainable Graph Neural Network Credit Risk &amp; Regulatory Compliance Platform
        </p>
      </div>

      {/* Centered Revolut-style Auth Card */}
      <div className="w-full max-w-[460px] rounded-3xl bg-[#121620] border border-white/[0.07] p-7 sm:p-8 shadow-2xl">
        {/* Role Toggle Tabs (Pill Switcher) */}
        <div className="grid grid-cols-2 gap-1.5 p-1.5 rounded-full bg-[#0D111A] border border-white/[0.06] mb-7">
          <button
            type="button"
            onClick={() => setActiveTab("borrower")}
            className={`rounded-full py-2.5 px-3 text-xs font-semibold transition-all duration-200 ${
              activeTab === "borrower"
                ? "bg-white text-black shadow-sm"
                : "text-[#8A94A6] hover:text-white"
            }`}
          >
            Borrower Portal
          </button>
          <button
            type="button"
            onClick={() => setActiveTab("underwriter")}
            className={`rounded-full py-2.5 px-3 text-xs font-semibold transition-all duration-200 ${
              activeTab === "underwriter"
                ? "bg-white text-black shadow-sm"
                : "text-[#8A94A6] hover:text-white"
            }`}
          >
            Underwriter Audit Console
          </button>
        </div>

        {activeTab === "borrower" ? (
          <form onSubmit={handleBorrowerSubmit} className="space-y-4">
            <div>
              <div className="text-base font-semibold text-white">
                Apply &amp; Check Credit Risk
              </div>
              <p className="text-xs text-[#8A94A6] mt-0.5">
                Simulate your live loan risk with our 2-layer Graph Attention Network
              </p>
            </div>

            <div className="space-y-3 pt-1">
              <div>
                <label className="block text-xs text-[#8A94A6] mb-1.5">
                  Full Name or Applicant ID
                </label>
                <div className="relative">
                  <User className="w-4 h-4 text-[#525C6C] absolute left-4 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    placeholder="e.g., Alex Mercer or SK_ID_100002"
                    className="w-full rounded-2xl bg-[#0D111A] border border-white/10 pl-11 pr-4 py-3 text-sm text-white placeholder-[#525C6C] focus:outline-none focus:border-white/25 transition-colors"
                  />
                </div>
              </div>

              <div>
                <label className="block text-xs text-[#8A94A6] mb-1.5">
                  Email / Username
                </label>
                <div className="relative">
                  <Mail className="w-4 h-4 text-[#525C6C] absolute left-4 top-1/2 -translate-y-1/2" />
                  <input
                    type="text"
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder="you@example.com"
                    className="w-full rounded-2xl bg-[#0D111A] border border-white/10 pl-11 pr-4 py-3 text-sm text-white placeholder-[#525C6C] focus:outline-none focus:border-white/25 transition-colors"
                  />
                </div>
              </div>

              <div>
                <label className="block text-xs text-[#8A94A6] mb-1.5">
                  Passcode
                </label>
                <div className="relative">
                  <Lock className="w-4 h-4 text-[#525C6C] absolute left-4 top-1/2 -translate-y-1/2" />
                  <input
                    type="password"
                    value={passcode}
                    onChange={(e) => setPasscode(e.target.value)}
                    placeholder="Enter passcode"
                    className="w-full rounded-2xl bg-[#0D111A] border border-white/10 pl-11 pr-4 py-3 text-sm text-white placeholder-[#525C6C] focus:outline-none focus:border-white/25 transition-colors"
                  />
                </div>
              </div>
            </div>

            <button
              type="submit"
              className="w-full mt-2 bg-white text-black font-semibold rounded-full hover:bg-zinc-200 py-3.5 px-6 transition-all duration-200 text-sm flex items-center justify-center gap-2"
            >
              Continue to Loan Assessment
              <ArrowRight className="w-4 h-4" />
            </button>

            {/* Quick Demo Sign-In Pills */}
            <div className="pt-4 border-t border-white/[0.06]">
              <div className="text-[11px] uppercase tracking-wider text-[#525C6C] font-medium mb-2.5 flex items-center gap-1.5">
                <Sparkles className="w-3 h-3 text-sky-400" />
                Quick Demo Sign-In
              </div>
              <div className="flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={handleQuickNewApplicant}
                  className="bg-[#1F2633] text-white hover:bg-[#2A3445] rounded-full py-2 px-3.5 border border-white/5 text-xs font-medium transition-colors"
                >
                  Sign in as New Applicant
                </button>
                <button
                  type="button"
                  onClick={handleQuickElena}
                  className="bg-red-500/10 text-red-300 hover:bg-red-500/20 rounded-full py-2 px-3.5 border border-red-500/20 text-xs font-medium transition-colors"
                >
                  Sign in as Elena Rostova
                </button>
              </div>
            </div>
          </form>
        ) : (
          <div className="space-y-5">
            <div>
              <div className="text-base font-semibold text-white">
                Underwriter Audit Console
              </div>
              <p className="text-xs text-[#8A94A6] mt-0.5">
                Inspect flagged applicants, 2-hop GNN attention weights, and FCRA/GDPR adverse action notices
              </p>
            </div>

            <div className="rounded-2xl bg-[#0D111A] border border-white/[0.06] p-4 space-y-2.5">
              <div className="flex items-center gap-2.5">
                <div className="h-8 w-8 rounded-full bg-[#1F2633] flex items-center justify-center">
                  <UserCheck className="w-4 h-4 text-white" />
                </div>
                <div>
                  <div className="text-xs font-semibold text-white">
                    Aarush Garg · Senior Underwriter
                  </div>
                  <div className="text-[11px] text-[#525C6C]">
                    Compliance Tier L2 · Audit Access Granted
                  </div>
                </div>
              </div>
              <div className="pt-2 border-t border-white/[0.05] flex items-center justify-between text-xs">
                <span className="text-[#8A94A6]">Active Queue Cases</span>
                <span className="font-mono text-white">
                  SK_ID_100002 · 260993 · 378939
                </span>
              </div>
            </div>

            <button
              type="button"
              onClick={onEnterUnderwriter}
              className="w-full bg-white text-black font-semibold rounded-full hover:bg-zinc-200 py-3.5 px-6 transition-all duration-200 text-sm flex items-center justify-center gap-2"
            >
              Open Underwriter Audit Console
              <ArrowRight className="w-4 h-4" />
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
