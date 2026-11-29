/** @type {import('next').NextConfig} */
const nextConfig = {
  // This spoke is proxied at whosyurgoat.app/vegas by the hub's vercel.json.
  basePath: '/vegas',
  assetPrefix: '/vegas',
  // The player page moved to its own tab. Old links keep working, query
  // string (`?p=...`) included - Next passes it through a redirect.
  async redirects() {
    return [
      { source: '/soccer/compare', destination: '/players/soccer', permanent: false },
    ];
  },
};

export default nextConfig;
