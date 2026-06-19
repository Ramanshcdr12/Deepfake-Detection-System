import { useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Crosshair,
  Eye,
  LoaderCircle,
  Map,
  Radar,
  ScanSearch,
  ShieldAlert,
} from "lucide-react";

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function ProgressBar({ value, danger }) {
  return (
    <div className="mt-3 h-3 overflow-hidden rounded-full bg-white/10">
      <div
        className={`h-full rounded-full transition-all duration-700 ${
          danger
            ? "bg-gradient-to-r from-danger to-rose-400"
            : "bg-gradient-to-r from-success to-emerald-300"
        }`}
        style={{ width: `${clamp(value, 0, 100)}%` }}
      />
    </div>
  );
}

function LoadingState() {
  return (
    <div className="glass-panel flex min-h-[360px] flex-col items-center justify-center p-8 text-center">
      <div className="flex h-16 w-16 items-center justify-center rounded-full border border-neonBlue/20 bg-neonBlue/10 text-neonCyan shadow-glow">
        <LoaderCircle className="h-8 w-8 animate-spin" />
      </div>
      <h3 className="mt-5 text-2xl font-semibold text-white">Running forensic reconstruction</h3>
      <p className="mt-3 max-w-lg text-sm leading-7 text-slate-400">
        Aligning the face, reconstructing authentic structure, measuring residual error, and extracting region-level anomaly evidence.
      </p>
      <div className="mt-6 h-2 w-full max-w-md overflow-hidden rounded-full bg-white/10">
        <div className="h-full w-1/3 animate-pulse rounded-full bg-gradient-to-r from-neonBlue to-rose-400" />
      </div>
    </div>
  );
}

function EmptyState() {
  return (
    <div className="glass-panel flex min-h-[360px] flex-col items-center justify-center p-8 text-center">
      <div className="rounded-[24px] border border-white/10 bg-white/[0.03] p-4 text-slate-300">
        <ShieldAlert className="h-8 w-8" />
      </div>
      <h3 className="mt-5 text-2xl font-semibold text-white">Forensic console ready</h3>
      <p className="mt-3 max-w-lg text-sm leading-7 text-slate-400">
        Upload a facial image to generate reconstruction-based anomaly maps, circled suspicious regions, and hover-level evidence scores.
      </p>
    </div>
  );
}

function ErrorState({ error }) {
  return (
    <div className="glass-panel flex min-h-[360px] flex-col items-center justify-center p-8 text-center">
      <div className="rounded-[24px] border border-danger/20 bg-danger/10 p-4 text-rose-300">
        <AlertTriangle className="h-8 w-8" />
      </div>
      <h3 className="mt-5 text-2xl font-semibold text-white">Backend request failed</h3>
      <p className="mt-3 max-w-lg text-sm leading-7 text-slate-400">{error}</p>
    </div>
  );
}

function MetricTile({ label, value, tone = "neutral" }) {
  const toneClass =
    tone === "danger" ? "text-rose-300" : tone === "success" ? "text-emerald-300" : "text-white";
  return (
    <div className="rounded-[18px] border border-white/10 bg-white/[0.03] p-4">
      <p className="text-xs uppercase tracking-[0.22em] text-slate-500">{label}</p>
      <p className={`mt-2 text-xl font-semibold ${toneClass}`}>{value}</p>
    </div>
  );
}

function ForensicImagePanel({ title, subtitle, src, icon: Icon }) {
  return (
    <div className="overflow-hidden rounded-[22px] border border-white/10 bg-slate-950/40">
      <div className="flex min-h-[74px] items-start gap-3 border-b border-white/10 p-4">
        <div className="rounded-2xl border border-neonBlue/20 bg-neonBlue/10 p-2 text-neonCyan">
          <Icon className="h-4 w-4" />
        </div>
        <div>
          <h4 className="text-sm font-semibold text-white">{title}</h4>
          <p className="mt-1 text-xs leading-5 text-slate-400">{subtitle}</p>
        </div>
      </div>
      {src ? (
        <img src={src} alt={title} className="aspect-square w-full object-cover" />
      ) : (
        <div className="flex aspect-square items-center justify-center text-sm text-slate-500">Not available</div>
      )}
    </div>
  );
}

function RegionList({ regions }) {
  if (!regions?.length) {
    return (
      <div className="rounded-[22px] border border-white/10 bg-slate-950/40 p-5 text-sm leading-7 text-slate-400">
        No stable suspicious contours passed the morphology and area filters.
      </div>
    );
  }

  return (
    <div className="grid gap-3">
      {regions.map((region) => (
        <div key={region.id} className="rounded-[18px] border border-white/10 bg-slate-950/40 p-4">
          <div className="flex items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <span
                className={`h-3 w-3 rounded-full ${
                  region.severity === "high" ? "bg-danger shadow-[0_0_18px_rgba(239,68,68,0.5)]" : "bg-yellow-300"
                }`}
              />
              <p className="text-sm font-semibold text-white">Region {region.id}</p>
            </div>
            <span className="text-xs uppercase tracking-[0.18em] text-slate-500">{region.severity}</span>
          </div>
          <div className="mt-3 grid gap-3 sm:grid-cols-3">
            <MetricTile label="Fake" value={`${region.fakeProbability}%`} tone="danger" />
            <MetricTile label="Error" value={region.peakScore.toFixed(3)} />
            <MetricTile label="Confidence" value={`${region.confidence}%`} />
          </div>
        </div>
      ))}
    </div>
  );
}

function InteractiveAnomalyViewer({ image, anomalyMap, regions, globalFake }) {
  const containerRef = useRef(null);
  const [hover, setHover] = useState(null);
  const gridSize = anomalyMap?.length || 0;

  const handlePointerMove = (event) => {
    if (!containerRef.current || !gridSize) {
      return;
    }
    const rect = containerRef.current.getBoundingClientRect();
    const x = clamp((event.clientX - rect.left) / rect.width, 0, 0.9999);
    const y = clamp((event.clientY - rect.top) / rect.height, 0, 0.9999);
    const col = Math.floor(x * gridSize);
    const row = Math.floor(y * gridSize);
    const score = anomalyMap[row]?.[col] ?? 0;
    const region = regions?.find(({ bbox }) => {
      const [rx, ry, rw, rh] = bbox;
      const px = x * 224;
      const py = y * 224;
      return px >= rx && px <= rx + rw && py >= ry && py <= ry + rh;
    });

    const fake = region ? region.fakeProbability : clamp(globalFake * 0.35 + score * 100 * 0.65, 0, 99);
    setHover({
      x: x * 100,
      y: y * 100,
      row,
      col,
      score,
      fake,
      real: clamp(100 - fake, 1, 100),
      confidence: region ? region.confidence : clamp(35 + score * 60, 35, 96),
      regionId: region?.id,
    });
  };

  return (
    <div className="rounded-[24px] border border-white/10 bg-slate-950/40 p-4">
      <div className="mb-4 flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="text-xs uppercase tracking-[0.25em] text-slate-500">Interactive Analysis</p>
          <h3 className="mt-2 text-xl font-semibold text-white">Hover anomaly inspector</h3>
        </div>
        <p className="text-sm text-slate-400">Patch grid: {gridSize ? `${gridSize} x ${gridSize}` : "unavailable"}</p>
      </div>

      <div
        ref={containerRef}
        onPointerMove={handlePointerMove}
        onPointerLeave={() => setHover(null)}
        className="relative mx-auto aspect-square w-full max-w-[680px] overflow-hidden rounded-[20px] border border-white/10 bg-black"
      >
        {image ? <img src={image} alt="Interactive anomaly overlay" className="h-full w-full object-cover" /> : null}
        <svg className="absolute inset-0 h-full w-full" viewBox="0 0 224 224" preserveAspectRatio="none">
          {regions?.map((region) => {
            const [x, y, w, h] = region.bbox;
            const color = region.severity === "high" ? "#ef4444" : "#fde047";
            return (
              <rect
                key={region.id}
                x={x}
                y={y}
                width={w}
                height={h}
                rx="8"
                fill="transparent"
                stroke={color}
                strokeWidth="1.7"
                strokeDasharray="4 3"
              />
            );
          })}
          {hover ? (
            <>
              <line x1={hover.x * 2.24} x2={hover.x * 2.24} y1="0" y2="224" stroke="#3ee7ff" strokeOpacity="0.65" />
              <line y1={hover.y * 2.24} y2={hover.y * 2.24} x1="0" x2="224" stroke="#3ee7ff" strokeOpacity="0.65" />
              <circle cx={hover.x * 2.24} cy={hover.y * 2.24} r="5" fill="none" stroke="#3ee7ff" strokeWidth="2" />
            </>
          ) : null}
        </svg>

        {hover ? (
          <div
            className="pointer-events-none absolute w-[230px] rounded-[18px] border border-neonCyan/25 bg-slate-950/95 p-4 text-left shadow-panel"
            style={{
              left: `${clamp(hover.x, 4, 68)}%`,
              top: `${clamp(hover.y, 4, 72)}%`,
            }}
          >
            <p className="text-xs uppercase tracking-[0.22em] text-neonCyan">
              {hover.regionId ? `Region ${hover.regionId}` : `Patch ${hover.row},${hover.col}`}
            </p>
            <div className="mt-3 space-y-2 text-sm">
              <div className="flex justify-between gap-3 text-slate-300">
                <span>Real Probability</span>
                <strong className="text-emerald-300">{hover.real.toFixed(2)}%</strong>
              </div>
              <div className="flex justify-between gap-3 text-slate-300">
                <span>Fake Probability</span>
                <strong className="text-rose-300">{hover.fake.toFixed(2)}%</strong>
              </div>
              <div className="flex justify-between gap-3 text-slate-300">
                <span>Error Score</span>
                <strong className="text-white">{hover.score.toFixed(4)}</strong>
              </div>
              <div className="flex justify-between gap-3 text-slate-300">
                <span>Confidence</span>
                <strong className="text-white">{hover.confidence.toFixed(2)}%</strong>
              </div>
            </div>
          </div>
        ) : null}
      </div>
    </div>
  );
}

export default function ResultCard({ result, isAnalyzing, error }) {
  const [threshold, setThreshold] = useState(0.65);

  useEffect(() => {
    if (result) {
      setThreshold(result.threshold || 0.65);
    }
  }, [result]);

  if (isAnalyzing) {
    return <LoadingState />;
  }

  if (error) {
    return <ErrorState error={error} />;
  }

  if (!result) {
    return <EmptyState />;
  }

  const isFake = result.fakeProbability >= threshold * 100;
  const confidence = isFake ? result.fakeProbability : result.realProbability;
  const prediction = isFake ? "FAKE" : "REAL";
  const summary = isFake
    ? "The uploaded face crossed the adjusted fake-risk threshold; suspicious regions are derived from autoencoder reconstruction error."
    : "The uploaded face stayed below the adjusted fake-risk threshold and reconstruction residuals are limited.";
  const forensic = result.forensicAnalysis;
  const regions = forensic?.regions || [];
  const anomalyPercent = forensic ? Math.round(forensic.anomalyScore * 10000) / 100 : 0;
  const autoencoderStatus = forensic?.autoencoderWeightsLoaded ? "Trained CAE" : "CAE fallback";

  const panels = [
    {
      title: "Uploaded Face",
      subtitle: "Aligned facial crop used for model and reconstruction analysis.",
      src: forensic?.originalFace,
      icon: Eye,
    },
    {
      title: "Reconstructed Face",
      subtitle: "Autoencoder estimate of authentic facial structure.",
      src: forensic?.reconstructedImage,
      icon: ScanSearch,
    },
    {
      title: "Error Map",
      subtitle: "Pixel-level reconstruction residuals normalized robustly.",
      src: forensic?.errorMapImage,
      icon: Map,
    },
    {
      title: "Anomaly Overlay",
      subtitle: "Transparent forensic heat overlay blended with facial detail.",
      src: forensic?.anomalyOverlayImage,
      icon: Radar,
    },
    {
      title: "Circled Regions",
      subtitle: "Contours drawn only after thresholding and morphology filtering.",
      src: forensic?.circledAnalysisImage,
      icon: Crosshair,
    },
    {
      title: "CNN Grad-CAM",
      subtitle: "Classifier focus map kept as secondary evidence.",
      src: result.explainabilityImage,
      icon: Radar,
    },
  ];

  return (
    <div className="glass-panel p-6 sm:p-7">
      <div className="mb-6 flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="text-xs uppercase tracking-[0.35em] text-slate-400">Forensic Result</p>
          <h2 className="mt-2 text-2xl font-semibold text-white">Autoencoder anomaly analysis</h2>
          <p className="mt-2 max-w-3xl text-sm leading-7 text-slate-400">
            The localization views below are generated from reconstruction differences, adaptive thresholds, and contour filtering.
          </p>
        </div>

        <div
          className={`inline-flex items-center gap-2 rounded-full border px-4 py-2 text-sm font-semibold ${
            isFake
              ? "border-danger/20 bg-danger/10 text-rose-200"
              : "border-success/20 bg-success/10 text-emerald-200"
          }`}
        >
          {isFake ? <AlertTriangle className="h-4 w-4" /> : <CheckCircle2 className="h-4 w-4" />}
          {prediction}
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-[1.15fr_0.85fr]">
        <div className="rounded-[24px] border border-white/10 bg-slate-950/40 p-5">
          <h3 className="text-3xl font-semibold text-white">
            {isFake ? "Manipulation Evidence Detected" : "No Strong Manipulation Evidence"}
          </h3>
          <p className="mt-3 max-w-2xl text-sm leading-7 text-slate-400">{summary}</p>

          <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <MetricTile label="Verdict" value={prediction} tone={isFake ? "danger" : "success"} />
            <MetricTile label="Confidence" value={`${confidence}%`} />
            <MetricTile label="Fake" value={`${result.fakeProbability}%`} tone="danger" />
            <MetricTile label="Anomaly" value={`${anomalyPercent}%`} />
          </div>
        </div>

        <div className="rounded-[24px] border border-white/10 bg-white/[0.03] p-5">
          <p className="text-xs uppercase tracking-[0.25em] text-slate-500">Evidence Fusion</p>
          <div className="mt-4 text-4xl font-semibold text-white">{confidence}%</div>
          <ProgressBar value={confidence} danger={isFake} />

          {/* Sensitivity Threshold Slider */}
          <div className="mt-6 rounded-2xl border border-white/5 bg-slate-950/20 p-4">
            <div className="flex items-center justify-between text-xs font-medium">
              <span className="text-slate-400">Sensitivity Threshold</span>
              <span className="text-neonCyan">{(threshold * 100).toFixed(0)}%</span>
            </div>
            <input
              type="range"
              min="0.15"
              max="0.95"
              step="0.01"
              value={threshold}
              onChange={(e) => setThreshold(parseFloat(e.target.value))}
              className="mt-3 w-full cursor-pointer accent-neonBlue"
            />
            <p className="mt-2 text-[10px] leading-relaxed text-slate-500">
              Decrease threshold to find more fakes (higher recall). Increase threshold to reduce false alarms on real images (higher precision).
            </p>
          </div>

          <div className="mt-6 grid gap-3">
            <MetricTile label="Real Probability" value={`${result.realProbability}%`} tone="success" />
            <MetricTile label="CNN Fake Score" value={`${result.classifierFakeProbability ?? result.fakeProbability}%`} />
            <MetricTile label="Suspicious Regions" value={regions.length} />
            <MetricTile label="Mode" value={autoencoderStatus} />
          </div>
        </div>
      </div>

      {forensic ? (
        <>
          <div className="mt-6 grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
            {panels.map((panel) => (
              <ForensicImagePanel key={panel.title} {...panel} />
            ))}
          </div>

          <div className="mt-6 grid gap-6 xl:grid-cols-[1fr_0.72fr]">
            <InteractiveAnomalyViewer
              image={forensic.anomalyOverlayImage || forensic.originalFace}
              anomalyMap={forensic.anomalyMap}
              regions={regions}
              globalFake={result.fakeProbability}
            />
            <div className="rounded-[24px] border border-white/10 bg-white/[0.03] p-5">
              <p className="text-xs uppercase tracking-[0.25em] text-slate-500">Region Evidence</p>
              <h3 className="mt-2 text-xl font-semibold text-white">Detected suspicious contours</h3>
              <p className="mt-2 text-sm leading-7 text-slate-400">
                Red regions are high residual zones; yellow regions are moderate residual zones after smoothing and area filtering.
              </p>
              <div className="mt-4">
                <RegionList regions={regions} />
              </div>
            </div>
          </div>
        </>
      ) : null}
    </div>
  );
}
