import vinext from "vinext";
import { defineConfig } from "vite";
import { cloudflare } from "@cloudflare/vite-plugin";
import { nitro } from "nitro/vite";
import { sites } from "./build/sites-vite-plugin";

const hostingConfig = await import("./.openai/hosting.json", {
  with: { type: "json" },
}).then(({ default: value }) => value);

// Vercel deploys the app through Nitro's Vercel preset. Keep this separate
// from vite.config.ts, which includes the Cloudflare Workers adapter.
export default defineConfig({
  plugins: [
    vinext(),
    sites(),
    cloudflare({
      viteEnvironment: { name: "rsc", childEnvironments: ["ssr"] },
      config: {
        main: "./worker/index.ts",
        compatibility_flags: ["nodejs_compat"],
        d1_databases: hostingConfig.d1
          ? [{
              binding: hostingConfig.d1,
              database_name: "site-creator-d1",
              database_id: "00000000-0000-4000-8000-000000000000",
            }]
          : [],
        r2_buckets: hostingConfig.r2
          ? [{ binding: hostingConfig.r2, bucket_name: "site-creator-r2" }]
          : [],
      },
    }),
    nitro(),
  ],
});
