# frontend

The TAKK practice app's page: a SvelteKit app (TypeScript, Vite, `adapter-static`). It is deployed
apart from the API ([`src/takk/`](../src/takk/README.md)) and never served by it: Vite proxies `/api`
to the server in development and in `preview`, and a deployed build reaches the API at
`VITE_API_BASE`. `src/lib/landmarks.ts` and `tracking.ts` hold the camera, the landmarker loop and the
common landmark layout; the components only show them.

```sh
uv run takk                       # the API, in another terminal
npm install                       # once
npm run dev                       # http://localhost:5173 (forward this port, not 8002)
npm run build && npm run preview  # the built site, http://localhost:4173
npm run check                     # svelte-check
npm test                          # the landmark layout, the smoothing and the Leitner boxes
```

`.github/workflows/pages.yml` deploys it to GitHub Pages on every push to `main` that touches
`frontend/`. A project site is served under `/<repo>/`, so the build sets `BASE_PATH` and every link
goes through `base` from `$app/paths`; `VITE_API_BASE` is a repository variable holding the API's
URL. Turn Pages on once under Settings → Pages with "GitHub Actions" as the source.
