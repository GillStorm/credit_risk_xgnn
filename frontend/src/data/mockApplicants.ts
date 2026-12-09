export type NodeRole = "target" | "healthy" | "defaulted";
export type MaskType = "ME" | "MX";

export interface GraphNodeMeta {
  id: string;
  label: string;
  role: NodeRole;
  hop: 0 | 1 | 2;
  position: { x: number; y: number };
  accountId: string;
  defaultHistory: string;
  attentionWeight: number;
  txVolume: string;
  linkReason: string;
}

export interface GraphEdgeMeta {
  id: string;
  source: string;
  target: string;
  attentionAlpha: number;
  isHighRisk: boolean;
}

export interface FeatureAttribution {
  id: string;
  label: string;
  shortLabel: string;
  contribution: number;
  maskType: MaskType;
  detail: string;
}

export interface ApplicantCase {
  id: string;
  name: string;
  bureauScore: number;
  requestedCreditLine: string;
  dtiRatio: number;
  annualIncome: string;
  baselineScore: number;
  baselineStatus: string;
  defaultProbability: number;
  networkLiftLabel: string;
  gatCertainty: number;
  riskTier: "HIGH" | "MODERATE" | "LOW";
  recommendation: string;
  flaggedAccounts: string[];
  regulatorySummary: string;
  featureAttributions: FeatureAttribution[];
  graphNodes: GraphNodeMeta[];
  graphEdges: GraphEdgeMeta[];
}

export const APPLICANT_CASES: ApplicantCase[] = [
  {
    id: "SK_ID_100002",
    name: "Elena Rostova",
    bureauScore: 542,
    requestedCreditLine: "$48,500",
    dtiRatio: 44.2,
    annualIncome: "$72,000",
    baselineScore: 31.2,
    baselineStatus: "Approved — Missed Contagion",
    defaultProbability: 78.4,
    networkLiftLabel: "+47.2% Network Risk Lift",
    gatCertainty: 94.6,
    riskTier: "HIGH",
    recommendation: "HIGH RISK - REJECTION RECOMMENDED",
    flaggedAccounts: ["u_402", "u_109"],
    regulatorySummary:
      "Under FCRA and GDPR regulations, this application was flagged primarily due to a 2-hop transaction reliance on defaulted accounts (u_402, u_109) and a DTI ratio of 44.2%.",
    featureAttributions: [
      {
        id: "contagion_402",
        label: "Transaction Contagion (Defaulted Node u_402)",
        shortLabel: "Txn Contagion (u_402)",
        contribution: 38,
        maskType: "ME",
        detail: "1-hop bureau co-obligor & P2P transfer exposure (α = 0.84)",
      },
      {
        id: "dti",
        label: "Debt-to-Income Ratio (>42%)",
        shortLabel: "DTI Ratio (44.2%)",
        contribution: 27,
        maskType: "MX",
        detail: "Monthly debt servicing exceeds 42% policy threshold",
      },
      {
        id: "ext_score",
        label: "Low External Bureau Score",
        shortLabel: "External Bureau Score",
        contribution: 19,
        maskType: "MX",
        detail: "Composite EXT_SOURCE_1/2/3 at -2.14 SD below cohort mean",
      },
      {
        id: "utilization",
        label: "Recent Credit Utilization Spike",
        shortLabel: "Utilization Spike",
        contribution: 11,
        maskType: "MX",
        detail: "Revolving credit draw increased +31% over trailing 60 days",
      },
    ],
    graphNodes: [
      {
        id: "target",
        label: "SK_ID_100002",
        role: "target",
        hop: 0,
        position: { x: 270, y: 205 },
        accountId: "SK_ID_100002 (Elena Rostova)",
        defaultHistory: "Pending Underwriting",
        attentionWeight: 1.0,
        txVolume: "$48,500 Req.",
        linkReason: "Target Ego Node",
      },
      {
        id: "u_402",
        label: "Node u_402",
        role: "defaulted",
        hop: 1,
        position: { x: 80, y: 105 },
        accountId: "u_402 · Bureau #5714462",
        defaultHistory: "Defaulted (90+ DPD · Charge-off)",
        attentionWeight: 0.84,
        txVolume: "$14,200",
        linkReason: "1-Hop Shared Bureau Co-Obligor & P2P Outflow",
      },
      {
        id: "u_109",
        label: "Node u_109",
        role: "defaulted",
        hop: 1,
        position: { x: 85, y: 310 },
        accountId: "u_109 · Bureau #5714491",
        defaultHistory: "Defaulted (Restructured)",
        attentionWeight: 0.78,
        txVolume: "$9,850",
        linkReason: "1-Hop Shared Bureau Guarantor Link",
      },
      {
        id: "u_218",
        label: "Node u_218",
        role: "healthy",
        hop: 1,
        position: { x: 465, y: 105 },
        accountId: "u_218 · Merchant Clearing",
        defaultHistory: "0 Defaults (Good Standing)",
        attentionWeight: 0.31,
        txVolume: "$6,400",
        linkReason: "Recurring Payroll & Utility Clearing",
      },
      {
        id: "u_514",
        label: "Node u_514",
        role: "healthy",
        hop: 2,
        position: { x: 470, y: 305 },
        accountId: "u_514 · Retail Checking",
        defaultHistory: "0 Defaults (Verified 48m)",
        attentionWeight: 0.22,
        txVolume: "$3,120",
        linkReason: "2-Hop Peer Transfer via u_218",
      },
      {
        id: "u_633",
        label: "Node u_633",
        role: "defaulted",
        hop: 2,
        position: { x: 265, y: 375 },
        accountId: "u_633 · Delinquent Line",
        defaultHistory: "Flagged (60+ DPD)",
        attentionWeight: 0.68,
        txVolume: "$7,900",
        linkReason: "2-Hop Settlement Cluster via u_109",
      },
    ],
    graphEdges: [
      { id: "e1", source: "target", target: "u_402", attentionAlpha: 0.84, isHighRisk: true },
      { id: "e2", source: "target", target: "u_109", attentionAlpha: 0.78, isHighRisk: true },
      { id: "e3", source: "u_109", target: "u_633", attentionAlpha: 0.68, isHighRisk: true },
      { id: "e4", source: "target", target: "u_218", attentionAlpha: 0.31, isHighRisk: false },
      { id: "e5", source: "u_218", target: "u_514", attentionAlpha: 0.22, isHighRisk: false },
    ],
  },
  {
    id: "SK_ID_260993",
    name: "Marcus Vance",
    bureauScore: 768,
    requestedCreditLine: "$25,000",
    dtiRatio: 18.5,
    annualIncome: "$115,000",
    baselineScore: 16.8,
    baselineStatus: "Approved — Clean Tabular",
    defaultProbability: 14.2,
    networkLiftLabel: "-2.6% Network Risk Reduction",
    gatCertainty: 96.8,
    riskTier: "LOW",
    recommendation: "LOW RISK - AUTO-APPROVED",
    flaggedAccounts: [],
    regulatorySummary:
      "Under FCRA and GDPR compliance audit, SK_ID_260993 passed automated underwriting with zero defaulted 1-hop or 2-hop counterparties (u_812, u_304, u_519) and a conservative DTI ratio of 18.5%.",
    featureAttributions: [
      {
        id: "bur_strong",
        label: "Strong Bureau History (Score 768)",
        shortLabel: "Strong Bureau History",
        contribution: -24,
        maskType: "MX",
        detail: "Zero delinquencies across 96 months; top 12% cohort credit score",
      },
      {
        id: "healthy_net",
        label: "Healthy Counterparty Cluster (u_812, u_304, u_519)",
        shortLabel: "Healthy Counterparty Cluster",
        contribution: -19,
        maskType: "ME",
        detail: "All 1-hop and 2-hop bureau peers maintain clean repayment records",
      },
      {
        id: "dti_low",
        label: "Low Debt-to-Income Ratio (18.5%)",
        shortLabel: "Low DTI (18.5%)",
        contribution: -14,
        maskType: "MX",
        detail: "Substantial monthly liquidity buffer on $115,000 annual income",
      },
    ],
    graphNodes: [
      {
        id: "target",
        label: "SK_ID_260993",
        role: "target",
        hop: 0,
        position: { x: 270, y: 205 },
        accountId: "SK_ID_260993 (Marcus Vance)",
        defaultHistory: "Clean Credit Record (Auto-Approved)",
        attentionWeight: 1.0,
        txVolume: "$25,000 Req.",
        linkReason: "Target Ego Node",
      },
      {
        id: "u_812",
        label: "Node u_812",
        role: "healthy",
        hop: 1,
        position: { x: 95, y: 115 },
        accountId: "u_812 · Prime Mortgage",
        defaultHistory: "0 Defaults (72m On-Time)",
        attentionWeight: 0.21,
        txVolume: "$3,200",
        linkReason: "1-Hop Prime Escrow Counterparty",
      },
      {
        id: "u_304",
        label: "Node u_304",
        role: "healthy",
        hop: 1,
        position: { x: 455, y: 115 },
        accountId: "u_304 · Treasury Payroll",
        defaultHistory: "0 Defaults (Verified Employer)",
        attentionWeight: 0.18,
        txVolume: "$9,580",
        linkReason: "1-Hop Direct Salary Settlement",
      },
      {
        id: "u_519",
        label: "Node u_519",
        role: "healthy",
        hop: 2,
        position: { x: 270, y: 365 },
        accountId: "u_519 · Wealth Custody",
        defaultHistory: "0 Defaults (Low Risk)",
        attentionWeight: 0.14,
        txVolume: "$6,400",
        linkReason: "2-Hop Verified Brokerage Link",
      },
    ],
    graphEdges: [
      { id: "e1", source: "target", target: "u_812", attentionAlpha: 0.21, isHighRisk: false },
      { id: "e2", source: "target", target: "u_304", attentionAlpha: 0.18, isHighRisk: false },
      { id: "e3", source: "u_812", target: "u_519", attentionAlpha: 0.14, isHighRisk: false },
      { id: "e4", source: "u_304", target: "u_519", attentionAlpha: 0.12, isHighRisk: false },
    ],
  },
  {
    id: "SK_ID_378939",
    name: "Priya Nair",
    bureauScore: 635,
    requestedCreditLine: "$35,000",
    dtiRatio: 38.9,
    annualIncome: "$64,000",
    baselineScore: 41.0,
    baselineStatus: "Borderline — Missed 2-Hop Link",
    defaultProbability: 52.8,
    networkLiftLabel: "+11.8% 2-Hop Risk Uplift",
    gatCertainty: 87.3,
    riskTier: "MODERATE",
    recommendation: "MODERATE RISK - MANUAL REVIEW",
    flaggedAccounts: ["u_901"],
    regulatorySummary:
      "Under FCRA and GDPR review, SK_ID_378939 was escalated for manual underwriting due to indirect 2-hop contagion from defaulted account (u_901) via healthy intermediary (u_610) and a DTI ratio of 38.9%.",
    featureAttributions: [
      {
        id: "indirect_901",
        label: "2-Hop Indirect Exposure (u_610 → u_901)",
        shortLabel: "2-Hop Contagion (u_901)",
        contribution: 21,
        maskType: "ME",
        detail: "Healthy 1-hop node u_610 linked to defaulted 2-hop account u_901 (α = 0.46)",
      },
      {
        id: "dti_mod",
        label: "Elevated Debt-to-Income Ratio (38.9%)",
        shortLabel: "DTI Ratio (38.9%)",
        contribution: 16,
        maskType: "MX",
        detail: "Approaching 42% threshold on $64,000 annual income",
      },
      {
        id: "bur_mod",
        label: "Near-Prime Bureau Score (635)",
        shortLabel: "Bureau Score (635)",
        contribution: 12,
        maskType: "MX",
        detail: "Mixed external bureau score profile requiring human verification",
      },
    ],
    graphNodes: [
      {
        id: "target",
        label: "SK_ID_378939",
        role: "target",
        hop: 0,
        position: { x: 270, y: 205 },
        accountId: "SK_ID_378939 (Priya Nair)",
        defaultHistory: "Borderline — Escalated L2",
        attentionWeight: 1.0,
        txVolume: "$35,000 Req.",
        linkReason: "Target Ego Node",
      },
      {
        id: "u_610",
        label: "Node u_610",
        role: "healthy",
        hop: 1,
        position: { x: 115, y: 175 },
        accountId: "u_610 · Shared Merchant",
        defaultHistory: "0 Defaults (Intermediary)",
        attentionWeight: 0.42,
        txVolume: "$4,800",
        linkReason: "1-Hop Healthy Intermediary Account",
      },
      {
        id: "u_901",
        label: "Node u_901",
        role: "defaulted",
        hop: 2,
        position: { x: 90, y: 340 },
        accountId: "u_901 · Charged-Off Line",
        defaultHistory: "Defaulted (120+ DPD)",
        attentionWeight: 0.46,
        txVolume: "$11,300",
        linkReason: "2-Hop Indirect Risk Propagation via u_610",
      },
      {
        id: "u_415",
        label: "Node u_415",
        role: "healthy",
        hop: 1,
        position: { x: 455, y: 175 },
        accountId: "u_415 · Payroll Checking",
        defaultHistory: "0 Defaults (Good Standing)",
        attentionWeight: 0.19,
        txVolume: "$5,300",
        linkReason: "1-Hop Salary Deposit Rail",
      },
    ],
    graphEdges: [
      { id: "e1", source: "target", target: "u_610", attentionAlpha: 0.42, isHighRisk: false },
      { id: "e2", source: "u_610", target: "u_901", attentionAlpha: 0.46, isHighRisk: true },
      { id: "e3", source: "target", target: "u_415", attentionAlpha: 0.19, isHighRisk: false },
    ],
  },
];
