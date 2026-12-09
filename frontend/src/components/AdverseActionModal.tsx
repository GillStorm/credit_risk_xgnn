"use client";

import React from "react";
import { AlertTriangle, CheckCircle2 } from "lucide-react";

interface AdverseActionModalProps {
  isOpen: boolean;
  applicantId: string;
  description: string;
  confirmed: boolean;
  onConfirm: () => void;
  onDismiss: () => void;
}

export function AdverseActionModal({
  isOpen,
  applicantId,
  description,
  confirmed,
  onConfirm,
  onDismiss,
}: AdverseActionModalProps) {
  if (!isOpen) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 backdrop-blur-xl bg-black/60"
      role="dialog"
      aria-modal="true"
      aria-labelledby="adverse-action-title"
    >
      <div className="bg-[#151A24] border border-white/10 rounded-3xl p-8 max-w-md w-full shadow-2xl text-center">
        {/* Top-centered Warning Icon */}
        <div className="flex justify-center mb-5">
          {confirmed ? (
            <div className="bg-emerald-500/10 text-emerald-400 p-4 rounded-2xl border border-emerald-500/20">
              <CheckCircle2 className="w-7 h-7" />
            </div>
          ) : (
            <div className="bg-amber-500/10 text-amber-400 p-4 rounded-2xl border border-amber-500/20">
              <AlertTriangle className="w-7 h-7" />
            </div>
          )}
        </div>

        {/* Header */}
        <h2
          id="adverse-action-title"
          className="text-xl font-semibold text-white tracking-tight mb-2"
        >
          {confirmed
            ? "Notice Dispatched & Logged"
            : "Adverse Action Notice Generated"}
        </h2>

        <div className="text-xs font-mono text-[#525C6C] mb-4">
          Case Reference · {applicantId}
        </div>

        {/* Regulatory Explanation */}
        <p className="text-sm text-[#8A94A6] leading-relaxed mb-7">
          {description}
        </p>

        {/* Bottom Actions */}
        <div className="space-y-3">
          <button
            type="button"
            onClick={confirmed ? onDismiss : onConfirm}
            className="w-full bg-white text-black font-semibold rounded-full hover:bg-zinc-200 py-3.5 px-6 transition-all duration-200 text-sm"
          >
            {confirmed ? "Done" : "Confirm & Send Notice"}
          </button>
          {!confirmed && (
            <button
              type="button"
              onClick={onDismiss}
              className="w-full py-2.5 text-sm font-medium text-[#8A94A6] hover:text-white transition-colors"
            >
              Dismiss
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
