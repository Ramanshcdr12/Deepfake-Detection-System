import { Cpu, Sparkles, Waves } from "lucide-react";

export default function Hero({ stats }) {
  return (
    <section className="pt-8">
      <div className="glass-panel-strong grid gap-8 overflow-hidden p-6 sm:p-8 lg:grid-cols-[1.3fr_0.8fr] lg:p-10">
        <div>
          <div className="inline-flex items-center gap-2 rounded-full border border-neonBlue/20 bg-neonBlue/10 px-4 py-2 text-xs uppercase tracking-[0.35em] text-sky-200">
            <Sparkles className="h-4 w-4" />
            Deepfake Detection System
          </div>

          <h1 className="mt-6 max-w-4xl text-4xl font-semibold leading-tight text-white sm:text-5xl lg:text-6xl">
            <span className="gradient-text">Deepfake Detection System</span>
          </h1>

          <p className="mt-5 max-w-2xl text-base leading-8 text-slate-300 sm:text-lg">
            Detect manipulated facial media and localize suspicious regions with reconstruction-based
            anomaly maps, circled evidence, and hover-level probability inspection.
          </p>

          <div className="mt-8 grid gap-4 sm:grid-cols-3">
            {stats.map((stat) => (
              <div
                key={stat.label}
                className="rounded-[24px] border border-white/10 bg-white/[0.03] p-4 transition duration-300 hover:-translate-y-1 hover:border-neonBlue/30"
              >
                <div className="text-lg font-semibold text-white">{stat.value}</div>
                <div className="mt-1 text-sm text-slate-400">{stat.label}</div>
              </div>
            ))}
          </div>
        </div>

        <div className="relative flex items-center justify-center">
          <div className="glass-panel relative w-full max-w-sm p-6">
            <div className="mx-auto flex h-48 w-48 items-center justify-center rounded-full border border-neonBlue/20 bg-[radial-gradient(circle_at_center,rgba(62,231,255,0.16),rgba(77,163,255,0.04)_45%,transparent_48%),linear-gradient(135deg,rgba(77,163,255,0.16),rgba(139,92,246,0.12))] shadow-glow animate-float">
              <div className="relative flex h-28 w-28 items-center justify-center rounded-full border border-white/10 bg-slate-950/70">
                <div className="absolute inset-0 overflow-hidden rounded-full">
                  <div className="mx-auto h-16 w-full bg-gradient-to-b from-transparent via-neonCyan/30 to-transparent animate-scan" />
                </div>
                <Cpu className="relative z-10 h-10 w-10 text-sky-200" />
              </div>
            </div>

            <div className="mt-6 space-y-3">
              <div className="flex items-center gap-3 rounded-2xl border border-white/10 bg-white/[0.03] p-3">
                <div className="rounded-2xl bg-emerald-500/10 p-2 text-emerald-300">
                  <Waves className="h-5 w-5" />
                </div>
                <div>
                  <div className="text-sm font-medium text-white">Autoencoder residuals</div>
                  <div className="text-xs text-slate-400">Reconstruction error drives localization</div>
                </div>
              </div>

              <div className="flex items-center gap-3 rounded-2xl border border-white/10 bg-white/[0.03] p-3">
                <div className="rounded-2xl bg-violet-500/10 p-2 text-violet-300">
                  <Sparkles className="h-5 w-5" />
                </div>
                <div>
                  <div className="text-sm font-medium text-white">Region explainability</div>
                  <div className="text-xs text-slate-400">Inspect patch scores with hover analysis</div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
