/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  // The CV service is a separate origin in development and behind the same
  // ingress in production; NEXT_PUBLIC_API_BASE decides which.
  env: {
    NEXT_PUBLIC_API_BASE: process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000",
  },
};
export default nextConfig;
