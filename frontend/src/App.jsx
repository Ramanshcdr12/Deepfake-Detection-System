import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  ArrowUpRight,
  ImagePlus,
  Radar,
  ScanSearch,
  Shield,
  Sparkles,
} from "lucide-react";
import Footer from "./components/Footer";
import Hero from "./components/Hero";
import Navbar from "./components/Navbar";
import ResultCard from "./components/ResultCard";
import UploadPanel from "./components/UploadPanel";

const API_BASE_URL = "http://127.0.0.1:8000";

const stats = [
  { label: "Primary Engine", value: "Conv Autoencoder" },
  { label: "Localization", value: "Pixel Residuals" },
  { label: "Explainability", value: "Hover Regions" },
];

const featureCards = [
  {
    icon: Shield,
    title: "Reconstruction Evidence",
    body: "Suspicious regions are produced from autoencoder residuals, not decorative or random heatmaps.",
  },
  {
    icon: Radar,
    title: "Region Localization",
    body: "Adaptive thresholds and morphology filters isolate stable facial anomaly contours.",
  },
  {
    icon: ScanSearch,
    title: "Interactive Inspection",
    body: "Hover over image patches to inspect local reconstruction error and region-level fake probability.",
  },
];

function fileToBase64(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = reader.result;
      if (typeof result !== "string") {
        reject(new Error("Unable to read file."));
        return;
      }
      const [, base64] = result.split(",");
      resolve(base64);
    };
    reader.onerror = () => reject(new Error("File reading failed."));
    reader.readAsDataURL(file);
  });
}

export default function App() {
  const [mediaType, setMediaType] = useState("image");
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!file) {
      setPreviewUrl("");
      return undefined;
    }

    const url = URL.createObjectURL(file);
    setPreviewUrl(url);

    return () => URL.revokeObjectURL(url);
  }, [file]);

  useEffect(() => {
    setFile(null);
    setResult(null);
    setError("");
  }, [mediaType]);

  const fileAccept = useMemo(
    () =>
      mediaType === "image"
        ? "image/png,image/jpeg,image/jpg"
        : "video/mp4,video/avi,video/quicktime",
    [mediaType],
  );

  const insights = useMemo(
    () => [
      {
        icon: ImagePlus,
        label: "Align",
        copy: "Detect and crop the dominant face for stable reconstruction.",
      },
      {
        icon: Activity,
        label: "Reconstruct",
        copy: "Compare the image with the autoencoder's authentic-face estimate.",
      },
      {
        icon: Sparkles,
        label: "Localize",
        copy: "Review residual maps, contours, and hover-level scores.",
      },
    ],
    [],
  );

  const onSelectFile = (selected) => {
    if (!selected) {
      return;
    }
    setFile(selected);
    setResult(null);
    setError("");
  };

  const handleAnalyze = async () => {
    if (!file) {
      return;
    }

    setIsAnalyzing(true);
    setError("");
    setResult(null);

    try {
      const contentBase64 = await fileToBase64(file);
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          mediaType,
          filename: file.name,
          contentBase64,
          numFrames: 12,
        }),
      });

      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.error || "Prediction request failed.");
      }

      setResult(payload);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Unable to connect to the detection backend.",
      );
    } finally {
      setIsAnalyzing(false);
    }
  };

  return (
    <div className="relative overflow-hidden">
      <div className="pointer-events-none absolute inset-x-0 top-0 h-[30rem] bg-[linear-gradient(180deg,rgba(14,165,233,0.13),transparent_72%)]" />

      <Navbar />

      <main className="section-wrap relative z-10 pb-16">
        <Hero stats={stats} />

        <section className="mt-8 grid gap-6 lg:grid-cols-[1.4fr_0.8fr]">
          <UploadPanel
            mediaType={mediaType}
            setMediaType={setMediaType}
            onSelectFile={onSelectFile}
            previewUrl={previewUrl}
            file={file}
            accept={fileAccept}
            isDragging={isDragging}
            setIsDragging={setIsDragging}
            isAnalyzing={isAnalyzing}
            onAnalyze={handleAnalyze}
          />

          <aside className="space-y-6">
            <div className="glass-panel p-6">
              <div className="mb-5 flex items-center gap-3">
                <div className="rounded-2xl border border-neonBlue/20 bg-neonBlue/10 p-3 text-neonBlue">
                  <ArrowUpRight className="h-5 w-5" />
                </div>
                <div>
                  <p className="text-xs uppercase tracking-[0.35em] text-slate-400">Workflow</p>
                  <h2 className="text-xl font-semibold text-white">Forensic pipeline</h2>
                </div>
              </div>

              <div className="space-y-4">
                {insights.map(({ icon: Icon, label, copy }) => (
                  <div
                    key={label}
                    className="rounded-3xl border border-white/8 bg-white/[0.03] p-4 transition duration-300 hover:-translate-y-1 hover:border-neonBlue/30"
                  >
                    <div className="mb-3 flex h-11 w-11 items-center justify-center rounded-2xl bg-gradient-to-br from-neonBlue/20 to-neonPurple/20 text-neonCyan">
                      <Icon className="h-5 w-5" />
                    </div>
                    <h3 className="text-base font-semibold text-white">{label}</h3>
                    <p className="mt-1 text-sm leading-6 text-slate-400">{copy}</p>
                  </div>
                ))}
              </div>
            </div>

            <div className="glass-panel p-6">
              <p className="text-xs uppercase tracking-[0.35em] text-slate-400">Highlights</p>
              <div className="mt-4 grid gap-4">
                {featureCards.map(({ icon: Icon, title, body }) => (
                  <div
                    key={title}
                    className="rounded-3xl border border-white/8 bg-slate-950/40 p-4 transition duration-300 hover:border-neonPurple/30"
                  >
                    <div className="mb-3 flex h-10 w-10 items-center justify-center rounded-2xl bg-white/5 text-violet-300">
                      <Icon className="h-5 w-5" />
                    </div>
                    <h3 className="text-base font-semibold text-white">{title}</h3>
                    <p className="mt-1 text-sm leading-6 text-slate-400">{body}</p>
                  </div>
                ))}
              </div>
            </div>
          </aside>
        </section>

        <section className="mt-8">
          <ResultCard result={result} isAnalyzing={isAnalyzing} error={error} />
        </section>
      </main>

      <Footer />
    </div>
  );
}
