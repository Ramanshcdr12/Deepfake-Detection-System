/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx,ts,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#050816",
        panel: "#0a1026",
        panelSoft: "#101936",
        neonBlue: "#4da3ff",
        neonPurple: "#8b5cf6",
        neonCyan: "#3ee7ff",
        success: "#22c55e",
        danger: "#ef4444",
      },
      fontFamily: {
        sans: ["Space Grotesk", "system-ui", "sans-serif"],
      },
      boxShadow: {
        glow: "0 0 40px rgba(77, 163, 255, 0.22)",
        panel: "0 28px 80px rgba(3, 7, 18, 0.45)",
      },
      backgroundImage: {
        "hero-grid":
          "radial-gradient(circle at top left, rgba(77,163,255,0.18), transparent 28%), radial-gradient(circle at top right, rgba(139,92,246,0.14), transparent 24%), linear-gradient(180deg, #030712 0%, #050816 48%, #060a1b 100%)",
      },
      keyframes: {
        float: {
          "0%, 100%": { transform: "translateY(0px)" },
          "50%": { transform: "translateY(-8px)" },
        },
        pulseSoft: {
          "0%, 100%": { boxShadow: "0 0 0 rgba(77, 163, 255, 0.2)" },
          "50%": { boxShadow: "0 0 28px rgba(77, 163, 255, 0.28)" },
        },
        scan: {
          "0%": { transform: "translateY(-120%)" },
          "100%": { transform: "translateY(360%)" },
        },
      },
      animation: {
        float: "float 5s ease-in-out infinite",
        "pulse-soft": "pulseSoft 2.8s ease-in-out infinite",
        scan: "scan 2.2s linear infinite",
      },
    },
  },
  plugins: [],
};
