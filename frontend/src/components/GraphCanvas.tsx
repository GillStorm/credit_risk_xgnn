"use client";

import React, { useEffect, useMemo, useState } from "react";
import {
  Background,
  BackgroundVariant,
  Controls,
  Edge,
  Handle,
  MarkerType,
  Node,
  NodeProps,
  Position,
  ReactFlow,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { Activity, AlertCircle, Network, ShieldAlert, X } from "lucide-react";
import { ApplicantCase, GraphNodeMeta } from "@/data/mockApplicants";

interface AccountNodeData extends Record<string, unknown> {
  meta: GraphNodeMeta;
  isSelected: boolean;
}

function AccountNode({ data }: NodeProps<Node<AccountNodeData>>) {
  const { meta, isSelected } = data;

  const styleByRole = {
    target:
      "bg-[#1A1518] border-amber-400/90 text-white shadow-[0_0_25px_rgba(245,158,11,0.22)] ring-2 ring-red-500/30",
    defaulted:
      "bg-[#221218] border-red-500/80 text-white shadow-[0_0_20px_rgba(239,68,68,0.2)]",
    healthy:
      "bg-[#131C2B] border-sky-400/50 text-white shadow-[0_0_16px_rgba(56,189,248,0.12)]",
  }[meta.role];

  const dotColor = {
    target: "bg-amber-400",
    defaulted: "bg-red-500",
    healthy: "bg-sky-400",
  }[meta.role];

  return (
    <div
      className={`px-3.5 py-2.5 rounded-2xl border transition-all duration-150 min-w-[142px] cursor-pointer ${styleByRole} ${
        isSelected ? "scale-[1.04] ring-2 ring-white/60" : "hover:brightness-110"
      }`}
    >
      <Handle type="target" position={Position.Left} className="!opacity-0" />
      <Handle type="source" position={Position.Right} className="!opacity-0" />
      <div className="flex items-center justify-between gap-2 mb-1">
        <span className="inline-flex items-center gap-1.5 text-[10px] uppercase tracking-wider text-[#8A94A6] font-medium">
          <span className={`h-2 w-2 rounded-full ${dotColor}`} />
          {meta.hop === 0 ? "Target" : `${meta.hop}-Hop`}
        </span>
        {meta.hop > 0 && (
          <span className="text-[10px] font-mono text-[#8A94A6]">
            α={meta.attentionWeight.toFixed(2)}
          </span>
        )}
      </div>
      <div className="text-xs font-semibold font-mono text-white truncate">
        {meta.label}
      </div>
      <div className="text-[11px] text-[#8A94A6] truncate mt-0.5">
        {meta.role === "defaulted"
          ? "Defaulted"
          : meta.role === "target"
          ? "Applicant"
          : "Healthy"}
      </div>
    </div>
  );
}

const nodeTypes = { accountNode: AccountNode };

interface GraphCanvasProps {
  applicant: ApplicantCase;
}

export function GraphCanvas({ applicant }: GraphCanvasProps) {
  const [selectedNode, setSelectedNode] = useState<GraphNodeMeta | null>(null);

  // Reset inspected node whenever the active applicant changes.
  useEffect(() => {
    const firstFlagged =
      applicant.graphNodes.find((n) => n.role === "defaulted") ??
      applicant.graphNodes[0] ??
      null;
    setSelectedNode(firstFlagged);
  }, [applicant]);

  const nodes: Node<AccountNodeData>[] = useMemo(
    () =>
      applicant.graphNodes.map((meta) => ({
        id: meta.id,
        type: "accountNode",
        position: meta.position,
        data: {
          meta,
          isSelected: selectedNode?.id === meta.id,
        },
      })),
    [applicant.graphNodes, selectedNode]
  );

  const edges: Edge[] = useMemo(
    () =>
      applicant.graphEdges.map((edge) => ({
        id: edge.id,
        source: edge.source,
        target: edge.target,
        animated: edge.isHighRisk,
        label: `α = ${edge.attentionAlpha.toFixed(2)}`,
        labelStyle: {
          fill: edge.isHighRisk ? "#FCA5A5" : "#8A94A6",
          fontSize: 10,
          fontFamily: "JetBrains Mono, ui-monospace, monospace",
          fontWeight: 600,
        },
        labelBgStyle: {
          fill: "#0D111A",
          fillOpacity: 0.9,
        },
        labelBgPadding: [6, 3],
        labelBgBorderRadius: 6,
        style: {
          stroke: edge.isHighRisk ? "#EF4444" : "rgba(148, 163, 184, 0.35)",
          strokeWidth: edge.isHighRisk ? 2.4 : 1.4,
        },
        markerEnd: {
          type: MarkerType.ArrowClosed,
          color: edge.isHighRisk ? "#EF4444" : "rgba(148, 163, 184, 0.45)",
          width: 14,
          height: 14,
        },
      })),
    [applicant.graphEdges]
  );

  return (
    <div className="space-y-4">
      {/* Compact Borrower Summary Banner */}
      <div className="rounded-3xl bg-[#121620] border border-white/[0.07] p-5">
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
          <div>
            <div className="text-xs text-[#525C6C] mb-1">Applicant</div>
            <div className="text-sm font-semibold text-white truncate">
              {applicant.name}
            </div>
            <div className="text-xs text-[#8A94A6] font-mono">{applicant.id}</div>
          </div>

          <div>
            <div className="text-xs text-[#525C6C] mb-1">Bureau Score</div>
            <div className="text-base font-semibold font-mono tabular-nums text-white">
              {applicant.bureauScore}
            </div>
            <div className="text-xs text-[#8A94A6]">FICO / External</div>
          </div>

          <div>
            <div className="text-xs text-[#525C6C] mb-1">Requested Credit</div>
            <div className="text-base font-semibold font-mono tabular-nums text-white">
              {applicant.requestedCreditLine}
            </div>
            <div className="text-xs text-[#8A94A6]">Income {applicant.annualIncome}</div>
          </div>

          <div>
            <div className="text-xs text-[#525C6C] mb-1">Debt-to-Income</div>
            <div
              className={`text-base font-semibold font-mono tabular-nums ${
                applicant.dtiRatio > 40 ? "text-red-400" : "text-emerald-400"
              }`}
            >
              {applicant.dtiRatio.toFixed(1)}%
            </div>
            <div className="text-xs text-[#8A94A6]">
              {applicant.dtiRatio > 40 ? "Above 42% Limit" : "Within Policy"}
            </div>
          </div>
        </div>
      </div>

      {/* Interactive 2-Hop Network Canvas */}
      <div className="rounded-3xl bg-[#121620] border border-white/[0.07] p-5">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div className="flex items-center gap-2.5">
            <div className="h-8 w-8 rounded-xl bg-[#1F2633] flex items-center justify-center">
              <Network className="w-4 h-4 text-white" />
            </div>
            <div>
              <h2 className="text-sm font-semibold text-white">
                2-Hop Transaction &amp; Bureau Network
              </h2>
              <p className="text-xs text-[#8A94A6]">
                Click any connected node to inspect GAT attention weight and default history
              </p>
            </div>
          </div>

          {/* Legend Pills */}
          <div className="flex flex-wrap items-center gap-2 text-[11px]">
            <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-500/10 text-amber-300 border border-amber-500/20 px-2.5 py-1">
              <span className="h-1.5 w-1.5 rounded-full bg-amber-400" />
              Target
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-sky-500/10 text-sky-300 border border-sky-500/20 px-2.5 py-1">
              <span className="h-1.5 w-1.5 rounded-full bg-sky-400" />
              Healthy
            </span>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-red-500/10 text-red-400 border border-red-500/20 px-2.5 py-1">
              <span className="h-1.5 w-1.5 rounded-full bg-red-500" />
              Defaulted
            </span>
          </div>
        </div>

        <div className="relative h-[470px] w-full rounded-2xl bg-[#0D111A] border border-white/[0.06] overflow-hidden">
          <ReactFlow
            nodes={nodes}
            edges={edges}
            nodeTypes={nodeTypes}
            fitView
            fitViewOptions={{ padding: 0.2 }}
            onNodeClick={(_, node) => {
              const clicked = applicant.graphNodes.find((n) => n.id === node.id);
              if (clicked) setSelectedNode(clicked);
            }}
            proOptions={{ hideAttribution: true }}
          >
            <Background
              variant={BackgroundVariant.Lines}
              gap={28}
              size={1}
              color="rgba(255, 255, 255, 0.035)"
            />
            <Controls showInteractive={false} />
          </ReactFlow>

          {/* Clickable Node Inspection Drawer */}
          {selectedNode && (
            <div className="absolute bottom-4 right-4 left-4 sm:left-auto sm:w-[320px] rounded-2xl bg-[#151A24]/95 backdrop-blur-xl border border-white/10 p-4 shadow-2xl z-20">
              <div className="flex items-start justify-between gap-2 mb-3">
                <div className="flex items-center gap-2">
                  {selectedNode.role === "defaulted" ? (
                    <ShieldAlert className="w-4 h-4 text-red-400 shrink-0" />
                  ) : (
                    <Activity className="w-4 h-4 text-sky-400 shrink-0" />
                  )}
                  <span className="text-xs font-semibold font-mono text-white truncate">
                    {selectedNode.accountId}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => setSelectedNode(null)}
                  className="text-[#8A94A6] hover:text-white transition-colors"
                  aria-label="Close node inspector"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              <div className="space-y-2 text-xs">
                <div className="flex justify-between gap-2">
                  <span className="text-[#8A94A6]">Default History</span>
                  <span
                    className={`font-medium text-right ${
                      selectedNode.role === "defaulted"
                        ? "text-red-400"
                        : "text-white"
                    }`}
                  >
                    {selectedNode.defaultHistory}
                  </span>
                </div>
                <div className="flex justify-between gap-2">
                  <span className="text-[#8A94A6]">Edge Attention Weight</span>
                  <span className="font-mono font-semibold text-white tabular-nums">
                    α = {selectedNode.attentionWeight.toFixed(2)}
                  </span>
                </div>
                <div className="flex justify-between gap-2">
                  <span className="text-[#8A94A6]">Transaction Volume</span>
                  <span className="font-mono text-white tabular-nums">
                    {selectedNode.txVolume}
                  </span>
                </div>
                <div className="pt-2 border-t border-white/[0.06] flex items-start gap-1.5 text-[11px] text-[#8A94A6]">
                  <AlertCircle className="w-3.5 h-3.5 shrink-0 mt-0.5 text-[#525C6C]" />
                  <span>{selectedNode.linkReason}</span>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
