import { FileVideo2, ImageIcon, LoaderCircle, UploadCloud } from "lucide-react";

function ToggleButton({ active, children, onClick }) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`flex-1 rounded-full px-4 py-3 text-sm font-semibold transition ${
        active
          ? "bg-gradient-to-r from-neonBlue to-neonPurple text-white shadow-glow"
          : "text-slate-400 hover:text-white"
      }`}
    >
      {children}
    </button>
  );
}

export default function UploadPanel({
  mediaType,
  setMediaType,
  onSelectFile,
  previewUrl,
  file,
  accept,
  isDragging,
  setIsDragging,
  isAnalyzing,
  onAnalyze,
}) {
  const onDrop = (event) => {
    event.preventDefault();
    setIsDragging(false);
    const dropped = event.dataTransfer.files?.[0];
    onSelectFile(dropped);
  };

  return (
    <div className="glass-panel p-6 sm:p-7">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="text-xs uppercase tracking-[0.35em] text-slate-400">Upload Section</p>
          <h2 className="mt-2 text-2xl font-semibold text-white">Analyze facial evidence</h2>
          <p className="mt-2 max-w-xl text-sm leading-7 text-slate-400">
            Drag and drop a face image to reconstruct authentic structure, compute residual error,
            and localize suspicious manipulated regions.
          </p>
        </div>

        <div className="flex rounded-full border border-white/10 bg-slate-950/50 p-1">
          <ToggleButton active={mediaType === "image"} onClick={() => setMediaType("image")}>
            Image
          </ToggleButton>
          <ToggleButton active={mediaType === "video"} onClick={() => setMediaType("video")}>
            Video
          </ToggleButton>
        </div>
      </div>

      <div
        onDragOver={(event) => {
          event.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={onDrop}
        className={`group mt-6 rounded-[28px] border border-dashed p-5 transition duration-300 ${
          isDragging
            ? "border-neonBlue bg-neonBlue/10"
            : "border-white/10 bg-slate-950/40 hover:border-neonBlue/30 hover:bg-white/[0.03]"
        }`}
      >
        <label className="block cursor-pointer">
          <input
            type="file"
            accept={accept}
            className="hidden"
            onChange={(event) => onSelectFile(event.target.files?.[0])}
          />

          <div className="flex min-h-[260px] flex-col items-center justify-center rounded-[24px] border border-white/8 bg-[linear-gradient(180deg,rgba(16,25,54,0.9),rgba(4,8,21,0.92))] px-6 py-10 text-center">
            <div className="mb-5 flex h-16 w-16 items-center justify-center rounded-3xl border border-neonBlue/20 bg-gradient-to-br from-neonBlue/20 to-neonPurple/20 text-neonCyan shadow-glow transition duration-300 group-hover:scale-105">
              <UploadCloud className="h-8 w-8" />
            </div>

            <h3 className="text-xl font-semibold text-white">Drag & drop your {mediaType}</h3>
            <p className="mt-3 max-w-md text-sm leading-7 text-slate-400">
              Drop a file here or click to browse. Image analysis returns reconstruction maps,
              contour evidence, and hover-level anomaly scores.
            </p>

            <div className="mt-6 flex flex-wrap justify-center gap-3">
              <span className="rounded-full border border-white/10 bg-white/[0.03] px-4 py-2 text-xs uppercase tracking-[0.2em] text-slate-300">
                {mediaType === "image" ? "JPG PNG JPEG" : "MP4 AVI MOV"}
              </span>
              <span className="rounded-full border border-neonPurple/20 bg-neonPurple/10 px-4 py-2 text-xs uppercase tracking-[0.2em] text-violet-200">
                Forensic preview
              </span>
            </div>
          </div>
        </label>
      </div>

      <div className="mt-6 grid gap-6 lg:grid-cols-[1fr_auto] lg:items-end">
        <div className="rounded-[28px] border border-white/10 bg-slate-950/40 p-4">
          <div className="mb-3 flex items-center gap-2 text-sm text-slate-300">
            {mediaType === "image" ? (
              <ImageIcon className="h-4 w-4 text-sky-300" />
            ) : (
              <FileVideo2 className="h-4 w-4 text-violet-300" />
            )}
            Preview
          </div>

          {previewUrl ? (
            mediaType === "image" ? (
              <img
                src={previewUrl}
                alt="Uploaded preview"
                className="h-[260px] w-full rounded-[22px] object-cover"
              />
            ) : (
              <video
                src={previewUrl}
                controls
                className="h-[260px] w-full rounded-[22px] bg-slate-950 object-cover"
              />
            )
          ) : (
            <div className="flex h-[260px] items-center justify-center rounded-[22px] border border-dashed border-white/10 bg-white/[0.02] text-center text-sm leading-7 text-slate-500">
              Upload a file to generate a live preview here.
            </div>
          )}
        </div>

        <div className="space-y-4 lg:w-[280px]">
          <div className="rounded-[24px] border border-white/10 bg-white/[0.03] p-4">
            <p className="text-xs uppercase tracking-[0.3em] text-slate-400">Selected file</p>
            <p className="mt-3 truncate text-sm font-medium text-white">
              {file ? file.name : "No file uploaded yet"}
            </p>
            <p className="mt-2 text-sm text-slate-400">
              {file ? `${(file.size / (1024 * 1024)).toFixed(2)} MB` : "Waiting for upload"}
            </p>
            <p className="mt-2 text-xs leading-6 text-slate-500">
              {mediaType === "image"
                ? "Image uploads run CNN classification plus autoencoder residual localization."
                : "Video uploads sample frames, detect faces, and score the clip with the CNN model."}
            </p>
          </div>

          <button
            type="button"
            onClick={onAnalyze}
            disabled={!file || isAnalyzing}
            className="flex w-full items-center justify-center gap-2 rounded-[20px] bg-gradient-to-r from-neonBlue to-neonPurple px-5 py-4 text-sm font-semibold text-white shadow-glow transition duration-300 hover:-translate-y-1 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {isAnalyzing ? <LoaderCircle className="h-4 w-4 animate-spin" /> : <UploadCloud className="h-4 w-4" />}
            {isAnalyzing ? "Analyzing..." : `Run ${mediaType === "image" ? "Image" : "Video"} Detection`}
          </button>
        </div>
      </div>
    </div>
  );
}
