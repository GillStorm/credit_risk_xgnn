"use client";

import React from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ClipboardCheck,
  FileWarning,
  GitCompareArrows,
  Sparkles,
} from "lucide-react";
import { ApplicantCase } from "@/data/mockApplicants";

interface RiskGaugeCardProps {
  applicant: ApplicantCase;
  manualReviewRequested: boolean;
  noticeSent: boolean;
  onTriggerAdverseAction: () => void;
  onRequestManualReview: () => void;
}

export function RiskGaugeCard({
  applicant,
  manualReviewRequested,
  noticeSent,
  onTriggerAdverseAction,
  onRequestManualReview,
}: RiskGaugeCardProps) {
  const prob = applicant.defaultProbability;
  const tier = applicant.riskTier;

  // Semicircular arc geometry (radius = 84, arcLength = pi * 84 ≈ 263.89)
  const radius = 84;
  const arcLength = Math.PI * radius;
  const clamped = Math.max(0, Math.min(100, prob));
  const dashOffset = arcLength * (1 - clamped / 100);

  const badgeStyle = {
    HIGH: "bg-red-500/10 text-red-400 border-red-500/20",
    MODERATE: "bg-amber-500/10 text-amber-400 border-amber-500/20",
    LOW: "bg-emerald-500/10 text-emerald-400 border-emerald-500/20",
  }[tier];

  const gaugeGradientStops = {
    HIGH: { start: "#F59E0B", mid: "#EF4444", end: "#DC2626" },
    MODERATE: { start: "#22C55E", mid: "#F59E0B", end: "#D97706" },
    LOW: { start: "#10B981", mid: "#34D399", end: "#059669" },
  }[tier];

  const liftColor = {
    HIGH: "text-red-400",
    MODERATE: "text-amber-400",
    LOW: "text-emerald-400",
  }[tier];

  return (
    <div className="space-y-4">
      {/* Risk Gauge & Tabular vs. CreditGAT Comparison Card */}
      <div className="rounded-3xl bg-[#121620] border border-white/[0.07] p-6">
        <div className="flex items-center justify-between gap-2 mb-2">
          <span className="text-xs font-medium uppercase tracking-wider text-[#8A94A6]">
            GAT Risk Assessment
          </span>
          <button
            type="button"
            onClick={onTriggerAdverseAction}
            className="inline-flex items-center gap-1.5 rounded-full bg-[#1F2633] hover:bg-[#2A3445] border border-white/5 px-3 py-1 text-[11px] font-medium text-[#8A94A6] hover:text-white transition-colors"
          >
            <FileWarning className="w-3 h-3" />
            Audit Flags
          </button>
        </div>

        {/* Semicircular Revolut-style Risk Gauge */}
        <div className="flex flex-col items-center pt-2 pb-2">
          <div className="relative w-[220px] h-[126px] flex items-end justify-center">
            <svg viewBox="0 0 200 112" className="w-full h-full overflow-visible">
              <defs>
                <linearGradient id={`riskGrad-${tier}`} x1="0%" y1="0%" x2="100%" y2="0%">
                  <stop offset="0%" stopColor={gaugeGradientStops.start} />
                  <stop offset="50%" stopColor={gaugeGradientStops.mid} />
                  <stop offset="100%" stopColor={gaugeGradientStops.end} />
                </linearGradient>
              </defs>
              <path
                d="M 16 100 A 84 84 0 0 1 184 100"
                fill="none"
                stroke="rgba(255, 255, 255, 0.08)"
                strokeWidth="14"
                strokeLinecap="round"
              />
              <path
                d="M 16 100 A 84 84 0 0 1 184 100"
                fill="none"
                stroke={`url(#riskGrad-${tier})`}
                strokeWidth="14"
                strokeLinecap="round"
                strokeDasharray={arcLength}
                strokeDashoffset={dashOffset}
                className="transition-all duration-500 ease-out"
              />
            </svg>

            <div className="absolute bottom-1 text-center">
              <div className="text-[11px] uppercase tracking-wider text-[#8A94A6]">
                P(Default)
              </div>
              <div className="text-4xl font-semibold tracking-tight font-mono tabular-nums text-white">
                {prob.toFixed(1)}%
              </div>
            </div>
          </div>

          {/* Risk Recommendation Pill */}
          <div className="mt-3">
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-semibold tracking-wide border ${badgeStyle}`}
            >
              {tier === "LOW" ? (
                <CheckCircle2 className="w-3.5 h-3.5" />
              ) : (
                <AlertTriangle className="w-3.5 h-3.5" />
              )}
              {applicant.recommendation}
            </span>
          </div>

          {/* Attention Confidence Pill */}
          <div className="mt-4 w-full rounded-2xl bg-[#161C28] border border-white/[0.05] px-4 py-3 flex items-center justify-between">
            <span className="inline-flex items-center gap-2 text-xs text-[#8A94A6]">
              <Sparkles className="w-3.5 h-3.5 text-sky-400" />
              Attention Confidence
            </span>
            <span className="text-xs font-semibold font-mono tabular-nums text-white">
              {applicant.gatCertainty.toFixed(1)}% Multi-Head GAT Certainty
            </span>
          </div>

          {/* Tabular Baseline vs. CreditGAT Benchmark Strip */}
          <div className="mt-3 w-full rounded-2xl bg-[#0D111A] border border-white/[0.06] px-4 py-3.5 space-y-2">
            <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-[#525C6C] font-medium">
              <GitCompareArrows className="w-3.5 h-3.5" />
              Tabular Baseline vs. CreditGAT
            </div>
            <div className="flex items-center justify-between gap-2 text-xs">
              <span className="text-[#8A94A6]">Tabular Baseline (XGBoost):</span>
              <span className="font-mono tabular-nums text-white">
                {applicant.baselineScore.toFixed(1)}%{" "}
                <span className="text-[#8A94A6] font-sans">
                  ({applicant.baselineStatus})
                </span>
              </span>
            </div>
            <div className="flex items-center justify-between gap-2 text-xs pt-1 border-t border-white/[0.05]">
              <span className="text-white font-medium">CreditGAT-2L (Ours):</span>
              <span className={`font-mono font-semibold tabular-nums ${liftColor}`}>
                {prob.toFixed(1)}%{" "}
                <span className="font-sans font-medium">
                  ({applicant.networkLiftLabel})
                </span>
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Unified XAI Feature Attribution Breakdown */}
      <div className="rounded-3xl bg-[#121620] border border-white/[0.07] p-6">
        <div className="flex items-center justify-between mb-5">
          <div>
            <h3 className="text-sm font-semibold text-white">
              XAI Feature Attribution Breakdown
            </h3>
            <p className="text-xs text-[#8A94A6]">
              Unified network (<span className="font-mono">ME</span>) &amp; tabular (
              <span className="font-mono">MX</span>) risk drivers
            </p>
          </div>
          <span className="text-[11px] font-mono text-[#525C6C]">Δ Risk</span>
        </div>

        <div className="space-y-4">
          {applicant.featureAttributions.map((item) => {
            const isReducer = item.contribution < 0;
            const absVal = Math.abs(item.contribution);
            const barWidth = Math.min(100, Math.max(12, absVal * 2.3));
            const formattedPct = isReducer
              ? `${item.contribution}%`
              : `+${item.contribution}%`;

            const barColor = isReducer
              ? "bg-emerald-500"
              : tier === "MODERATE"
              ? "bg-amber-500"
              : "bg-red-500";

            const pctColor = isReducer
              ? "text-emerald-400"
              : tier === "MODERATE"
              ? "text-amber-400"
              : "text-red-400";

            const maskBadgeStyle =
              item.maskType === "ME"
                ? "bg-purple-500/10 text-purple-300 border-purple-500/20"
                : "bg-sky-500/10 text-sky-300 border-sky-500/20";

            return (
              <div key={item.id} className="space-y-1.5">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <span className="text-xs font-medium text-white truncate">
                      {item.label}
                    </span>
                    <span
                      className={`shrink-0 rounded-full border px-2 py-0.5 text-[10px] font-mono ${maskBadgeStyle}`}
                    >
                      {item.maskType === "ME"
                        ? "[Edge Mask ME]"
                        : "[Feature Mask MX]"}
                    </span>
                  </div>
                  <span
                    className={`shrink-0 font-mono text-xs font-semibold tabular-nums ${pctColor}`}
                  >
                    {formattedPct}
                  </span>
                </div>

                <div className="h-2 w-full rounded-full bg-white/[0.06] overflow-hidden">
                  <div
                    className={`h-full rounded-full transition-all duration-500 ${barColor}`}
                    style={{ width: `${barWidth}%` }}
                  />
                </div>

                <p className="text-[11px] text-[#525C6C] leading-snug">
                  {item.detail}
                </p>
              </div>
            );
          })}
        </div>

        {/* Action Triggers */}
        <div className="mt-6 flex flex-col gap-3">
          <button
            type="button"
            onClick={onTriggerAdverseAction}
            className="w-full bg-white text-black font-semibold rounded-full hover:bg-zinc-200 py-3.5 px-6 transition-all duration-200 text-sm flex items-center justify-center gap-2"
          >
            {noticeSent ? (
              <>
                <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                Adverse Action Notice Sent
              </>
            ) : tier === "LOW" ? (
              "Generate Compliance Approval Record"
            ) : (
              "Trigger Adverse Action Notice"
            )}
          </button>

          <button
            type="button"
            onClick={onRequestManualReview}
            className="w-full bg-[#1F2633] text-white hover:bg-[#2A3445] rounded-full py-3 px-5 border border-white/5 transition-all duration-200 text-sm font-medium flex items-center justify-center gap-2"
          >
            <ClipboardCheck className="w-4 h-4 text-[#8A94A6]" />
            {manualReviewRequested
              ? "Manual Review Queued (Compliance L2)"
              : "Request Manual Review"}
          </button>
        </div>
      </div>
    </div>
  );
}
