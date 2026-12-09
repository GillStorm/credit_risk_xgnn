import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Aegis Risk | Explainable GNN Credit Risk & Compliance Platform",
  description:
    "Interactive Graph Attention Network credit default assessment and GNNExplainer regulatory audit platform.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#080B11] text-white font-sans selection:bg-blue-500/30">
        {children}
      </body>
    </html>
  );
}
