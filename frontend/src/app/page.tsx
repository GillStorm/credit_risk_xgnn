"use client";

import React, { useCallback, useState } from "react";
import { AdverseActionModal } from "@/components/AdverseActionModal";
import { BorrowerSimulatorView } from "@/components/BorrowerSimulatorView";
import { DashboardLayout } from "@/components/DashboardLayout";
import { GraphCanvas } from "@/components/GraphCanvas";
import { RiskGaugeCard } from "@/components/RiskGaugeCard";
import { BorrowerSession, SignInView } from "@/components/SignInView";
import { APPLICANT_CASES, ApplicantCase } from "@/data/mockApplicants";

const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface BackendEvaluateResponse {
  applicant: {
    id: string;
    name: string;
    bureauScore: number;
    requestedCreditLine: string;
    dtiRatio: number;
    annualIncome: string;
  };
  baseline_score: number;
  gat_score: number;
  confidence: number;
  risk_tier: "HIGH" | "MODERATE" | "LOW";
  decision: string;
  nodes: ApplicantCase["graphNodes"];
  edges: ApplicantCase["graphEdges"];
  xai_attributions: ApplicantCase["featureAttributions"];
  regulatory_summary: string;
}

export default function HomePage() {
  const [roleView, setRoleView] = useState<
    "signin" | "borrower" | "underwriter"
  >("signin");
  const [borrowerSession, setBorrowerSession] = useState<BorrowerSession>({
    name: "Alex Mercer",
    email: "alex.mercer@example.com",
  });

  const [selectedCase, setSelectedCase] = useState<ApplicantCase>(
    APPLICANT_CASES[0]
  );
  const [inferenceMode, setInferenceMode] = useState<"live" | "fallback">(
    "fallback"
  );
  const [loadingCase, setLoadingCase] = useState(false);
  const [modalOpen, setModalOpen] = useState(false);
  const [sentNotices, setSentNotices] = useState<Record<string, boolean>>({});
  const [manualReviews, setManualReviews] = useState<Record<string, boolean>>({});

  const handleSelectCaseId = useCallback(async (skId: string) => {
    setModalOpen(false);
    const localMatch = APPLICANT_CASES.find(
      (c) => c.id.toUpperCase() === skId.toUpperCase()
    );

    setLoadingCase(true);
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 2500);

    try {
      const resp = await fetch(
        `${API_BASE_URL}/api/evaluate/${encodeURIComponent(skId)}`,
        { signal: controller.signal }
      );
      clearTimeout(timeoutId);

      if (!resp.ok) {
        throw new Error(`API returned ${resp.status}`);
      }

      const payload: BackendEvaluateResponse = await resp.json();
      const liftDelta = payload.gat_score - payload.baseline_score;
      const liftStr =
        liftDelta >= 0
          ? `+${liftDelta.toFixed(1)}% Network Risk Lift`
          : `${liftDelta.toFixed(1)}% Network Risk Reduction`;

      setSelectedCase({
        id: payload.applicant.id,
        name: localMatch?.name ?? payload.applicant.name,
        bureauScore: payload.applicant.bureauScore,
        requestedCreditLine: payload.applicant.requestedCreditLine,
        dtiRatio: payload.applicant.dtiRatio,
        annualIncome: payload.applicant.annualIncome,
        baselineScore: payload.baseline_score,
        baselineStatus:
          payload.baseline_score < 50
            ? "Approved — Missed Contagion"
            : "Flagged — Tabular",
        defaultProbability: payload.gat_score,
        networkLiftLabel: liftStr,
        gatCertainty: payload.confidence,
        riskTier: payload.risk_tier,
        recommendation: payload.decision,
        flaggedAccounts: payload.nodes
          .filter((n) => n.role === "defaulted")
          .map((n) => n.label),
        regulatorySummary: payload.regulatory_summary,
        featureAttributions: payload.xai_attributions,
        graphNodes: payload.nodes,
        graphEdges: payload.edges,
      });
      setInferenceMode("live");
    } catch {
      clearTimeout(timeoutId);
      setInferenceMode("fallback");
      if (localMatch) {
        setSelectedCase(localMatch);
      }
    } finally {
      setLoadingCase(false);
    }
  }, []);

  if (roleView === "signin") {
    return (
      <SignInView
        onEnterBorrower={(session) => {
          setBorrowerSession(session);
          setRoleView("borrower");
        }}
        onEnterUnderwriter={() => setRoleView("underwriter")}
      />
    );
  }

  if (roleView === "borrower") {
    return (
      <BorrowerSimulatorView
        session={borrowerSession}
        onSwitchRole={() => setRoleView("signin")}
      />
    );
  }

  const isNoticeSent = Boolean(sentNotices[selectedCase.id]);
  const isManualReviewRequested = Boolean(manualReviews[selectedCase.id]);

  return (
    <>
      <DashboardLayout
        cases={APPLICANT_CASES}
        selectedCase={selectedCase}
        inferenceMode={inferenceMode}
        loadingCase={loadingCase}
        onSelectCaseId={handleSelectCaseId}
        onSwitchRole={() => {
          setModalOpen(false);
          setRoleView("signin");
        }}
        leftColumn={<GraphCanvas applicant={selectedCase} />}
        rightColumn={
          <RiskGaugeCard
            applicant={selectedCase}
            manualReviewRequested={isManualReviewRequested}
            noticeSent={isNoticeSent}
            onTriggerAdverseAction={() => setModalOpen(true)}
            onRequestManualReview={() =>
              setManualReviews((prev) => ({
                ...prev,
                [selectedCase.id]: true,
              }))
            }
          />
        }
      />

      <AdverseActionModal
        isOpen={modalOpen}
        applicantId={selectedCase.id}
        description={selectedCase.regulatorySummary}
        confirmed={isNoticeSent}
        onConfirm={() =>
          setSentNotices((prev) => ({
            ...prev,
            [selectedCase.id]: true,
          }))
        }
        onDismiss={() => setModalOpen(false)}
      />
    </>
  );
}
