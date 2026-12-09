"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowLeftRight,
  Briefcase,
  CheckCircle2,
  DollarSign,
  GitCompareArrows,
  Loader2,
  ShieldCheck,
  Sparkles,
  TrendingUp,
  User,
  Users,
} from "lucide-react";
import { GraphCanvas } from "@/components/GraphCanvas";
import { BorrowerSession } from "@/components/SignInView";
import { ApplicantCase, FeatureAttribution } from "@/data/mockApplicants";

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

type CoSignerChoice = "none" | "u_812" | "u_402";

interface BorrowerSimulatorViewProps {
  session: BorrowerSession;
  onSwitchRole: () => void;
}

function buildLocalSimulationCase(
  name: string,
  annualIncome: number,
  requestedAmount: number,
  bureauScore: number,
  employmentYears: number,
  linkedNodeId: CoSignerChoice
): ApplicantCase {
  const safeIncome = Math.max(10000, annualIncome);
  const dtiRatio = Number(
    Math.min(
      65.0,
      Math.max(8.0, ((requestedAmount * 0.42 + 8000) / safeIncome) * 100)
    ).toFixed(1)
  );

  // Tabular XGBoost-style baseline (blind to co-signer contagion)
  const dtiPenalty = Math.max(0, (dtiRatio - 24) * 1.15);
  const bureauPenalty = Math.max(0, (700 - bureauScore) * 0.14);
  const tenureBonus = Math.min(8, employmentYears * 1.1);
  const baselineScore = Number(
    Math.min(88, Math.max(9, 18 + dtiPenalty + bureauPenalty - tenureBonus)).toFixed(1)
  );

  // CreditGAT-2L network adjustment
  let gatDelta = 0;
  if (linkedNodeId === "u_402") gatDelta = 42.6;
  else if (linkedNodeId === "u_812") gatDelta = -5.4;
  else gatDelta = dtiRatio > 38 ? 6.8 : -1.5;

  const gatScore = Number(
    Math.min(94.5, Math.max(8.5, baselineScore + gatDelta)).toFixed(1)
  );

  const riskTier: "HIGH" | "MODERATE" | "LOW" =
    gatScore >= 60 ? "HIGH" : gatScore >= 42 ? "MODERATE" : "LOW";

  const recommendation =
    riskTier === "HIGH"
      ? "HIGH RISK — FLAGGED"
      : riskTier === "MODERATE"
      ? "MANUAL REVIEW"
      : "APPROVED — LOW RISK";

  const certainty = Number(
    Math.min(97.8, 79 + Math.abs(gatScore - 50) * 0.42).toFixed(1)
  );

  const liftDiff = Number((gatScore - baselineScore).toFixed(1));
  const networkLiftLabel =
    liftDiff >= 0
      ? `+${liftDiff.toFixed(1)}% Network Risk Lift`
      : `${liftDiff.toFixed(1)}% Network Risk Reduction`;

  // Plain-English XAI Reason Codes
  const attributions: FeatureAttribution[] = [];
  if (linkedNodeId === "u_402") {
    attributions.push({
      id: "sim_u402",
      label: "Connected counterparty u_402 has a historical default",
      shortLabel: "Co-Signer u_402",
      contribution: 38,
      maskType: "ME",
      detail: "Direct 1-hop contagion link (α = 0.84) flagged by GNNExplainer",
    });
  } else if (linkedNodeId === "u_812") {
    attributions.push({
      id: "sim_u812",
      label: "Healthy co-signer u_812 reduces 2-hop contagion risk",
      shortLabel: "Co-Signer u_812",
      contribution: -19,
      maskType: "ME",
      detail: "0-default prime credit counterparty stabilizes neighborhood risk",
    });
  } else {
    attributions.push({
      id: "sim_knn",
      label: "Auto-linked via 2-hop bureau similarity peers",
      shortLabel: "Bureau Similarity",
      contribution: riskTier === "LOW" ? -12 : 14,
      maskType: "ME",
      detail: "Top-k cosine similarity neighbors in CreditGAT embedding space",
    });
  }

  attributions.push({
    id: "sim_dti",
    label: `Requested amount pushes DTI to ${dtiRatio.toFixed(1)}%`,
    shortLabel: `DTI ${dtiRatio.toFixed(1)}%`,
    contribution:
      dtiRatio >= 36
        ? Math.min(34, Math.round((dtiRatio - 20) * 1.15))
        : -Math.min(18, Math.round((36 - dtiRatio) * 0.85)),
    maskType: "MX",
    detail: `$${requestedAmount.toLocaleString()} loan on $${safeIncome.toLocaleString()} annual income`,
  });

  attributions.push({
    id: "sim_bureau",
    label:
      bureauScore < 640
        ? `Low external bureau score (${bureauScore})`
        : `Strong external bureau score (${bureauScore})`,
    shortLabel: `Bureau (${bureauScore})`,
    contribution:
      bureauScore < 640
        ? Math.min(26, Math.round((680 - bureauScore) * 0.16))
        : -Math.min(24, Math.round((bureauScore - 620) * 0.14)),
    maskType: "MX",
    detail: `GNNExplainer MX attribution across EXT_SOURCE_1/2/3`,
  });

  const coAlpha =
    linkedNodeId === "u_402"
      ? Number(Math.min(0.92, 0.74 + dtiRatio * 0.0025).toFixed(2))
      : 0.22;

  const graphNodes: ApplicantCase["graphNodes"] = [
    {
      id: "target",
      label: name || "New Applicant",
      role: "target",
      hop: 0,
      position: { x: 270, y: 205 },
      accountId: `${name} (TARGET)`,
      defaultHistory: `DTI ${dtiRatio.toFixed(1)}% · Bureau ${bureauScore}`,
      attentionWeight: 1.0,
      txVolume: `$${requestedAmount.toLocaleString()} Req.`,
      linkReason: "Live Simulated Applicant Node",
    },
    ...(linkedNodeId === "u_402"
      ? [
          {
            id: "u_402",
            label: "Node u_402",
            role: "defaulted" as const,
            hop: 1 as const,
            position: { x: 85, y: 110 },
            accountId: "u_402 · Prior Default Flagged",
            defaultHistory: "Defaulted (90+ DPD · Charge-off)",
            attentionWeight: coAlpha,
            txVolume: "$14,200",
            linkReason: "Selected Co-Signer Link",
          },
          {
            id: "u_109",
            label: "Node u_109",
            role: "defaulted" as const,
            hop: 2 as const,
            position: { x: 90, y: 315 },
            accountId: "u_109 · Linked Bureau Cluster",
            defaultHistory: "Defaulted (Restructured)",
            attentionWeight: 0.71,
            txVolume: "$9,850",
            linkReason: "2-Hop Contagion via u_402",
          },
        ]
      : linkedNodeId === "u_812"
      ? [
          {
            id: "u_812",
            label: "Node u_812",
            role: "healthy" as const,
            hop: 1 as const,
            position: { x: 85, y: 115 },
            accountId: "u_812 · Healthy Co-Signer",
            defaultHistory: "0 Defaults (72m On-Time)",
            attentionWeight: coAlpha,
            txVolume: "$6,400",
            linkReason: "Selected Healthy Co-Signer Link",
          },
          {
            id: "u_519",
            label: "Node u_519",
            role: "healthy" as const,
            hop: 2 as const,
            position: { x: 90, y: 310 },
            accountId: "u_519 · Prime Custody",
            defaultHistory: "0 Defaults",
            attentionWeight: 0.16,
            txVolume: "$4,200",
            linkReason: "2-Hop Healthy Peer via u_812",
          },
        ]
      : [
          {
            id: "u_304",
            label: "Node u_304",
            role: "healthy" as const,
            hop: 1 as const,
            position: { x: 95, y: 120 },
            accountId: "u_304 · Bureau Similarity",
            defaultHistory: "0 Defaults (Cohort Match)",
            attentionWeight: 0.34,
            txVolume: "$5,100",
            linkReason: "1-Hop Cosine Similarity Neighbor",
          },
        ]),
    {
      id: "u_218",
      label: "Node u_218",
      role: "healthy",
      hop: 1,
      position: { x: 465, y: 140 },
      accountId: "u_218 · Income Clearing",
      defaultHistory: "0 Defaults (Good Standing)",
      attentionWeight: 0.21,
      txVolume: `$${Math.round(safeIncome / 12).toLocaleString()}/mo`,
      linkReason: "1-Hop Payroll Similarity Peer",
    },
    {
      id: "u_710",
      label: "Node u_710",
      role: dtiRatio > 42 ? "defaulted" : "healthy",
      hop: 2,
      position: { x: 455, y: 315 },
      accountId: "u_710 · Cohort Peer",
      defaultHistory: dtiRatio > 42 ? "High DTI Stress Flag" : "0 Defaults",
      attentionWeight: dtiRatio > 42 ? 0.54 : 0.18,
      txVolume: "$7,400",
      linkReason: "2-Hop Bureau Feature Neighbor",
    },
  ];

  const graphEdges: ApplicantCase["graphEdges"] = [];
  if (linkedNodeId === "u_402") {
    graphEdges.push(
      { id: "se1", source: "target", target: "u_402", attentionAlpha: coAlpha, isHighRisk: true },
      { id: "se2", source: "u_402", target: "u_109", attentionAlpha: 0.71, isHighRisk: true }
    );
  } else if (linkedNodeId === "u_812") {
    graphEdges.push(
      { id: "se1", source: "target", target: "u_812", attentionAlpha: coAlpha, isHighRisk: false },
      { id: "se2", source: "u_812", target: "u_519", attentionAlpha: 0.16, isHighRisk: false }
    );
  } else {
    graphEdges.push({
      id: "se1",
      source: "target",
      target: "u_304",
      attentionAlpha: 0.34,
      isHighRisk: false,
    });
  }
  graphEdges.push(
    { id: "se3", source: "target", target: "u_218", attentionAlpha: 0.21, isHighRisk: false },
    {
      id: "se4",
      source: "u_218",
      target: "u_710",
      attentionAlpha: dtiRatio > 42 ? 0.54 : 0.18,
      isHighRisk: dtiRatio > 42,
    }
  );

  return {
    id: "SK_ID_SIMULATED",
    name,
    bureauScore,
    requestedCreditLine: `$${requestedAmount.toLocaleString()}`,
    dtiRatio,
    annualIncome: `$${safeIncome.toLocaleString()}`,
    baselineScore,
    baselineStatus:
      baselineScore < 50 ? "Approved — Tabular" : "Flagged — Tabular",
    defaultProbability: gatScore,
    networkLiftLabel,
    gatCertainty: certainty,
    riskTier,
    recommendation,
    flaggedAccounts: linkedNodeId === "u_402" ? ["u_402"] : [],
    regulatorySummary: `Simulated CreditGAT-2L assessment for ${name}: ${gatScore.toFixed(
      1
    )}% P(Default) with DTI ${dtiRatio.toFixed(1)}%.`,
    featureAttributions: attributions,
    graphNodes,
    graphEdges,
  };
}

export function BorrowerSimulatorView({
  session,
  onSwitchRole,
}: BorrowerSimulatorViewProps) {
  const [requestedAmount, setRequestedAmount] = useState<number>(
    session.preset?.requestedAmount ?? 35000
  );
  const [annualIncome, setAnnualIncome] = useState<number>(
    session.preset?.annualIncome ?? 75000
  );
  const [bureauScore, setBureauScore] = useState<number>(
    session.preset?.bureauScore ?? 680
  );
  const [employmentYears, setEmploymentYears] = useState<number>(
    session.preset?.employmentYears ?? 4
  );
  const [linkedNodeId, setLinkedNodeId] = useState<CoSignerChoice>(
    session.preset?.linkedNodeId ?? "none"
  );

  const [isEvaluating, setIsEvaluating] = useState(false);
  const [inferenceMode, setInferenceMode] = useState<"live" | "fallback">(
    "fallback"
  );

  const [evaluatedCase, setEvaluatedCase] = useState<ApplicantCase>(() =>
    buildLocalSimulationCase(
      session.name,
      session.preset?.annualIncome ?? 75000,
      session.preset?.requestedAmount ?? 35000,
      session.preset?.bureauScore ?? 680,
      session.preset?.employmentYears ?? 4,
      session.preset?.linkedNodeId ?? "none"
    )
  );

  const liveDti = useMemo(() => {
    const safeIncome = Math.max(10000, annualIncome || 10000);
    return Number(
      Math.min(
        65.0,
        Math.max(8.0, ((requestedAmount * 0.42 + 8000) / safeIncome) * 100)
      ).toFixed(1)
    );
  }, [annualIncome, requestedAmount]);

  const runEvaluation = useCallback(async () => {
    setIsEvaluating(true);
    const localCase = buildLocalSimulationCase(
      session.name,
      annualIncome,
      requestedAmount,
      bureauScore,
      employmentYears,
      linkedNodeId
    );

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 2500);

    try {
      const resp = await fetch(`${API_BASE_URL}/api/predict-custom`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: controller.signal,
        body: JSON.stringify({
          name: session.name,
          annual_income: annualIncome,
          requested_amount: requestedAmount,
          bureau_score: bureauScore,
          employment_years: employmentYears,
          linked_node_id: linkedNodeId,
        }),
      });
      clearTimeout(timeoutId);
      if (!resp.ok) throw new Error(`API ${resp.status}`);
      const payload = await resp.json();
      const liftDelta = payload.gat_score - payload.baseline_score;
      setEvaluatedCase({
        ...localCase,
        baselineScore: payload.baseline_score,
        defaultProbability: payload.gat_score,
        networkLiftLabel:
          liftDelta >= 0
            ? `+${liftDelta.toFixed(1)}% Network Risk Lift`
            : `${liftDelta.toFixed(1)}% Network Risk Reduction`,
        gatCertainty: payload.confidence,
        riskTier: payload.risk_tier,
        recommendation: payload.decision,
        graphNodes: payload.nodes,
        graphEdges: payload.edges,
        featureAttributions: payload.xai_attributions,
        regulatorySummary: payload.regulatory_summary,
      });
      setInferenceMode("live");
    } catch {
      clearTimeout(timeoutId);
      setEvaluatedCase(localCase);
      setInferenceMode("fallback");
    } finally {
      setIsEvaluating(false);
    }
  }, [
    annualIncome,
    bureauScore,
    employmentYears,
    linkedNodeId,
    requestedAmount,
    session.name,
  ]);

  // Trigger initial evaluation on mount when switching in via Quick Demo pills.
  useEffect(() => {
    runEvaluation();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [session]);

  const tier = evaluatedCase.riskTier;
  const prob = evaluatedCase.defaultProbability;
  const radius = 84;
  const arcLength = Math.PI * radius;
  const dashOffset = arcLength * (1 - Math.max(0, Math.min(100, prob)) / 100);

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
    <div
      className="min-h-screen bg-[#080B11] text-white relative overflow-x-hidden"
      style={{
        backgroundImage:
          "radial-gradient(circle at 12% 4%, rgba(24, 49, 83, 0.25) 0%, transparent 45%)",
      }}
    >
      {/* Top Navigation */}
      <header className="sticky top-0 z-30 border-b border-white/[0.06] bg-[#080B11]/80 backdrop-blur-xl">
        <div className="max-w-[1440px] mx-auto px-4 sm:px-6 lg:px-8 h-20 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3.5">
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
                Borrower Portal · Live Loan Risk Simulator
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            <div className="hidden sm:flex items-center gap-2 rounded-full bg-[#121620] border border-white/[0.07] pl-2.5 pr-4 py-1.5">
              <div className="h-7 w-7 rounded-full bg-[#1F2633] flex items-center justify-center">
                <User className="w-3.5 h-3.5 text-[#8A94A6]" />
              </div>
              <div className="leading-tight">
                <div className="text-xs font-medium text-white">
                  {session.name}
                </div>
                <div className="text-[11px] text-[#525C6C]">Borrower</div>
              </div>
            </div>

            <button
              type="button"
              onClick={onSwitchRole}
              className="bg-[#1F2633] text-white hover:bg-[#2A3445] rounded-full py-2.5 px-4 border border-white/5 text-xs font-medium inline-flex items-center gap-2 transition-colors"
            >
              <ArrowLeftRight className="w-3.5 h-3.5 text-[#8A94A6]" />
              Switch Role / Sign Out
            </button>
          </div>
        </div>
      </header>

      {/* Main 2-Column Workspace */}
      <main className="max-w-[1440px] mx-auto px-4 sm:px-6 lg:px-8 py-6 lg:py-8">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left Column: Loan Application & Network Inputs */}
          <section className="lg:col-span-5 space-y-6">
            <div className="rounded-3xl bg-[#121620] border border-white/[0.07] p-6 space-y-6">
              <div>
                <h2 className="text-base font-semibold text-white">
                  Loan Application &amp; Network Inputs
                </h2>
                <p className="text-xs text-[#8A94A6] mt-0.5">
                  Adjust loan terms or link a co-signer node to test GNN contagion sensitivity
                </p>
              </div>

              {/* Requested Loan Amount (Primary Input + Slider) */}
              <div className="rounded-2xl bg-[#0D111A] border border-white/[0.06] p-5 space-y-4">
                <div className="flex items-center justify-between gap-2">
                  <label className="text-xs font-medium uppercase tracking-wider text-[#8A94A6]">
                    Requested Loan Amount
                  </label>
                  <span
                    className={`rounded-full px-2.5 py-0.5 text-[11px] font-mono font-semibold border ${
                      liveDti > 42
                        ? "bg-red-500/10 text-red-400 border-red-500/20"
                        : liveDti > 35
                        ? "bg-amber-500/10 text-amber-400 border-amber-500/20"
                        : "bg-emerald-500/10 text-emerald-400 border-emerald-500/20"
                    }`}
                  >
                    Live DTI: {liveDti.toFixed(1)}%
                  </span>
                </div>

                <div className="flex items-center gap-2">
                  <DollarSign className="w-6 h-6 text-[#8A94A6]" />
                  <input
                    type="number"
                    min={5000}
                    max={150000}
                    step={1000}
                    value={requestedAmount}
                    onChange={(e) =>
                      setRequestedAmount(
                        Math.max(5000, Math.min(150000, Number(e.target.value) || 5000))
                      )
                    }
                    className="w-full bg-transparent text-3xl font-semibold font-mono tabular-nums text-white focus:outline-none"
                  />
                </div>

                <input
                  type="range"
                  min={5000}
                  max={150000}
                  step={1000}
                  value={requestedAmount}
                  onChange={(e) => setRequestedAmount(Number(e.target.value))}
                  className="w-full accent-white cursor-pointer"
                />
                <div className="flex justify-between text-[11px] font-mono text-[#525C6C]">
                  <span>$5,000</span>
                  <span>$75,000</span>
                  <span>$150,000</span>
                </div>
              </div>

              {/* Financial Profile Inputs */}
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3.5">
                <div className="rounded-2xl bg-[#0D111A] border border-white/[0.06] p-3.5">
                  <label className="flex items-center gap-1.5 text-[11px] text-[#8A94A6] mb-1.5">
                    <DollarSign className="w-3.5 h-3.5 text-[#525C6C]" />
                    Annual Income
                  </label>
                  <input
                    type="number"
                    min={15000}
                    max={500000}
                    step={1000}
                    value={annualIncome}
                    onChange={(e) => setAnnualIncome(Number(e.target.value) || 15000)}
                    className="w-full bg-transparent text-base font-semibold font-mono tabular-nums text-white focus:outline-none"
                  />
                </div>

                <div className="rounded-2xl bg-[#0D111A] border border-white/[0.06] p-3.5">
                  <label className="flex items-center gap-1.5 text-[11px] text-[#8A94A6] mb-1.5">
                    <TrendingUp className="w-3.5 h-3.5 text-[#525C6C]" />
                    Bureau Score
                  </label>
                  <input
                    type="number"
                    min={300}
                    max={850}
                    value={bureauScore}
                    onChange={(e) =>
                      setBureauScore(
                        Math.max(300, Math.min(850, Number(e.target.value) || 300))
                      )
                    }
                    className="w-full bg-transparent text-base font-semibold font-mono tabular-nums text-white focus:outline-none"
                  />
                </div>

                <div className="rounded-2xl bg-[#0D111A] border border-white/[0.06] p-3.5">
                  <label className="flex items-center gap-1.5 text-[11px] text-[#8A94A6] mb-1.5">
                    <Briefcase className="w-3.5 h-3.5 text-[#525C6C]" />
                    Tenure (Years)
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={40}
                    value={employmentYears}
                    onChange={(e) =>
                      setEmploymentYears(Math.max(0, Math.min(40, Number(e.target.value) || 0)))
                    }
                    className="w-full bg-transparent text-base font-semibold font-mono tabular-nums text-white focus:outline-none"
                  />
                </div>
              </div>

              {/* Relational Network / Co-Signer Selector */}
              <div className="space-y-2.5">
                <label className="flex items-center gap-2 text-xs font-medium text-[#8A94A6]">
                  <Users className="w-3.5 h-3.5 text-sky-400" />
                  Relational Network / Co-Signer Selector
                </label>
                <div className="space-y-2">
                  {[
                    {
                      id: "none" as CoSignerChoice,
                      title: "None (Auto-link via Bureau Similarity)",
                      tone: "border-white/10 text-white",
                    },
                    {
                      id: "u_812" as CoSignerChoice,
                      title: "Co-Signer: Node u_812 (Healthy Credit History)",
                      tone: "border-emerald-500/30 text-emerald-300",
                    },
                    {
                      id: "u_402" as CoSignerChoice,
                      title: "Co-Signer: Node u_402 (Prior Default Flagged)",
                      tone: "border-red-500/30 text-red-300",
                    },
                  ].map((opt) => {
                    const selected = linkedNodeId === opt.id;
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        onClick={() => setLinkedNodeId(opt.id)}
                        className={`w-full text-left rounded-2xl px-4 py-3 text-xs font-medium border transition-all duration-150 flex items-center justify-between ${
                          selected
                            ? `bg-[#1F2633] ${opt.tone} ring-1 ring-white/25`
                            : "bg-[#0D111A] border-white/[0.06] text-[#8A94A6] hover:text-white hover:bg-[#161C28]"
                        }`}
                      >
                        <span>{opt.title}</span>
                        <span
                          className={`h-2.5 w-2.5 rounded-full ${
                            selected ? "bg-white" : "bg-white/10"
                          }`}
                        />
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Primary Evaluate CTA */}
              <button
                type="button"
                disabled={isEvaluating}
                onClick={runEvaluation}
                className="w-full bg-white text-black font-semibold rounded-full hover:bg-zinc-200 py-3.5 px-6 transition-all duration-200 text-sm flex items-center justify-center gap-2 disabled:opacity-60"
              >
                {isEvaluating ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    Running CreditGAT + GNNExplainer...
                  </>
                ) : (
                  <>
                    <Sparkles className="w-4 h-4" />
                    Evaluate Credit Risk with GNN
                  </>
                )}
              </button>
            </div>
          </section>

          {/* Right Column: Live Risk Verdict, 2-Hop Ego Subgraph & Plain-English XAI */}
          <section className="lg:col-span-7 space-y-6">
            {/* Instant Risk Decision + XAI Reason Codes */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              {/* Instant Risk Decision Card */}
              <div className="rounded-3xl bg-[#121620] border border-white/[0.07] p-6 flex flex-col justify-between">
                <div className="text-xs font-medium uppercase tracking-wider text-[#8A94A6] mb-2">
                  Instant Risk Verdict
                </div>

                <div className="flex flex-col items-center py-2">
                  <div className="relative w-[200px] h-[116px] flex items-end justify-center">
                    <svg viewBox="0 0 200 112" className="w-full h-full overflow-visible">
                      <defs>
                        <linearGradient id={`simGrad-${tier}`} x1="0%" y1="0%" x2="100%" y2="0%">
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
                        stroke={`url(#simGrad-${tier})`}
                        strokeWidth="14"
                        strokeLinecap="round"
                        strokeDasharray={arcLength}
                        strokeDashoffset={dashOffset}
                        className="transition-all duration-500 ease-out"
                      />
                    </svg>
                    <div className="absolute bottom-1 text-center">
                      <div className="text-[10px] uppercase tracking-wider text-[#8A94A6]">
                        P(Default)
                      </div>
                      <div className="text-3xl font-semibold font-mono tabular-nums text-white">
                        {prob.toFixed(1)}%
                      </div>
                    </div>
                  </div>

                  <span
                    className={`mt-3 inline-flex items-center gap-1.5 rounded-full px-3.5 py-1.5 text-xs font-semibold border ${badgeStyle}`}
                  >
                    {tier === "LOW" ? (
                      <CheckCircle2 className="w-3.5 h-3.5" />
                    ) : (
                      <AlertTriangle className="w-3.5 h-3.5" />
                    )}
                    {evaluatedCase.recommendation}
                  </span>
                </div>

                {/* XGBoost vs. CreditGAT-2L Comparison */}
                <div className="mt-4 rounded-2xl bg-[#0D111A] border border-white/[0.06] px-4 py-3 space-y-1.5 text-xs">
                  <div className="flex items-center gap-1.5 text-[10px] uppercase tracking-wider text-[#525C6C] font-medium">
                    <GitCompareArrows className="w-3 h-3" />
                    XGBoost vs. CreditGAT-2L
                  </div>
                  <div className="flex justify-between">
                    <span className="text-[#8A94A6]">Tabular Baseline:</span>
                    <span className="font-mono text-white">
                      {evaluatedCase.baselineScore.toFixed(1)}%
                    </span>
                  </div>
                  <div className="flex justify-between pt-1 border-t border-white/[0.05]">
                    <span className="text-white font-medium">CreditGAT-2L:</span>
                    <span className={`font-mono font-semibold ${liftColor}`}>
                      {prob.toFixed(1)}% ({evaluatedCase.networkLiftLabel})
                    </span>
                  </div>
                </div>
              </div>

              {/* Plain-English XAI Reason Codes */}
              <div className="rounded-3xl bg-[#121620] border border-white/[0.07] p-6">
                <div className="mb-4">
                  <h3 className="text-sm font-semibold text-white">
                    Plain-English XAI Reason Codes
                  </h3>
                  <p className="text-xs text-[#8A94A6]">
                    Top 3 GNNExplainer factors driving your score
                  </p>
                </div>

                <div className="space-y-4">
                  {evaluatedCase.featureAttributions.slice(0, 3).map((item) => {
                    const isReducer = item.contribution < 0;
                    const barWidth = Math.min(
                      100,
                      Math.max(14, Math.abs(item.contribution) * 2.3)
                    );
                    return (
                      <div key={item.id} className="space-y-1.5">
                        <div className="flex items-start justify-between gap-2">
                          <div className="space-y-1 min-w-0">
                            <div className="text-xs font-medium text-white leading-snug">
                              {item.label}
                            </div>
                            <span
                              className={`inline-block rounded-full border px-2 py-0.5 text-[10px] font-mono ${
                                item.maskType === "ME"
                                  ? "bg-purple-500/10 text-purple-300 border-purple-500/20"
                                  : "bg-sky-500/10 text-sky-300 border-sky-500/20"
                              }`}
                            >
                              {item.maskType === "ME"
                                ? "[Edge Mask ME]"
                                : "[Feature Mask MX]"}
                            </span>
                          </div>
                          <span
                            className={`shrink-0 font-mono text-xs font-semibold tabular-nums ${
                              isReducer
                                ? "text-emerald-400"
                                : tier === "MODERATE"
                                ? "text-amber-400"
                                : "text-red-400"
                            }`}
                          >
                            {isReducer ? `${item.contribution}%` : `+${item.contribution}%`}
                          </span>
                        </div>
                        <div className="h-2 w-full rounded-full bg-white/[0.06] overflow-hidden">
                          <div
                            className={`h-full rounded-full transition-all duration-500 ${
                              isReducer
                                ? "bg-emerald-500"
                                : tier === "MODERATE"
                                ? "bg-amber-500"
                                : "bg-red-500"
                            }`}
                            style={{ width: `${barWidth}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>

            {/* Live 2-Hop Ego Subgraph */}
            <GraphCanvas applicant={evaluatedCase} />
          </section>
        </div>
      </main>
    </div>
  );
}
