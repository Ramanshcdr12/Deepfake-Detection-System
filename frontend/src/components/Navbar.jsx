import { ShieldCheck } from "lucide-react";

export default function Navbar() {
  return (
    <header className="section-wrap relative z-10 pt-5">
      <div className="glass-panel flex items-center justify-between px-5 py-4 sm:px-6">
        <div className="flex items-center gap-3">
          <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-neonBlue/20 bg-gradient-to-br from-neonBlue/20 to-neonPurple/20 text-neonCyan shadow-glow">
            <ShieldCheck className="h-6 w-6" />
          </div>
          <div>
            <p className="text-sm font-semibold tracking-wide text-white">Deepfake Detection</p>
            <p className="text-xs uppercase tracking-[0.3em] text-slate-400">
              AI authenticity workspace
            </p>
          </div>
        </div>

        <div className="hidden rounded-full border border-neonBlue/20 bg-neonBlue/10 px-4 py-2 text-xs font-medium text-sky-200 sm:block">
          Secure Media Analysis
        </div>
      </div>
    </header>
  );
}
