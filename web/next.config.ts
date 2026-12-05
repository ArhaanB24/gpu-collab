import type { NextConfig } from "next";

// Static-ish frontend: all training happens in the browser, so no server features are needed.
const config: NextConfig = { reactStrictMode: false, turbopack: { root: import.meta.dirname } };
export default config;
