import type { NextConfig } from "next";
import { PHASE_DEVELOPMENT_SERVER } from "next/constants";

const tunnelHost = process.env.DEV_TUNNEL_HOST ?? "6824-2405-201-13-801f-81f8-85e4-1f13-34c7.ngrok-free.app";

export default function config(phase: string): NextConfig {
  const base: NextConfig = {
    reactStrictMode: false,
    devIndicators: false,
    turbopack: { root: import.meta.dirname },
  };
  if (phase !== PHASE_DEVELOPMENT_SERVER) return base;

  return {
    ...base,
    allowedDevOrigins: [tunnelHost],
    env: { NEXT_PUBLIC_DEV_TUNNEL_HOST: tunnelHost },
    async rewrites() {
      return ["/api/:path*", "/ws/:path*"].map((source) => ({
        source,
        destination: `http://127.0.0.1:8000${source}`,
      }));
    },
  };
}
