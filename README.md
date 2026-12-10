# Madhur Mongia — Portfolio

Interactive WebGL2 portfolio and systems workbench.

**Live site:** [madhur-mongia.netlify.app](https://madhur-mongia.netlify.app)

![Hero — operator console and portal gate inside the machine hall](preview/hero.jpg)

## Overview

A single scroll-driven WebGL2 world built around custom machined instruments representing real production systems:

- **Operator console & interactive shell** (`press /`) — a working command line over the 3D scene.
- **Event-driven loyalty pipeline** — a 5-layer exploded instrument (`Platform → Ingest → Persist → Dispatch → Observe`) paired with a deterministic, timer-free circuit-breaker & outbox simulation (`received = processed + queued + inFlight`).
- **Cross-chain Proof of Humanity registry** — twin Ethereum & Gnosis towers with live state transitions, plus an interactive face-embedding duplicate finder.
- **CRM sync speed tunnel & experience timeline** — scaled 500× replay lanes and machined date rails, ending at a split-flap on-call clock.
- **Accessible by default** — static semantic HTML readable without JS, full keyboard/touch navigation, reduced-motion mode, and WebGL poster fallbacks.

![Exploded five-layer pipeline instrument](preview/pipeline.jpg)

## Architecture & Engineering Highlights

- **Bespoke WebGL2 post-processing pipeline (`src/world/post.ts`)** — replaces generic `three/examples/jsm` passes with a fused fullscreen-triangle pipeline: `R11F_G11F_B10F` MSAA scene target, 0.375× GTAO + Poisson bilateral denoise (`R8`), AO-aware 8-level downsample/upsample bloom pyramid, and inline SMAA 1x + tone-mapping/film-finish pass (falling back to two-pass SMAA during multi-tap warp flights).
- **Zero-dependency scroll & animation engine (`src/scroll-engine.ts`)** — single `requestAnimationFrame` clock, composable per-element transform poses (`x`, `y`, `rotate`, `skewY`, `scale`), timelines, `quickTo`, and batched single-read scroll triggers — cutting initial critical JS by ~46% (`~47 kB` gzipped) with zero GSAP runtime.
- **Off-main-thread asset loading & VRAM hygiene (`src/world/objects/surface.ts`, `src/world/objects/common.ts`)** — Meshopt worker decoding for quantized GLBs, `createImageBitmap` off-main-thread WebP decoding with post-upload bitmap release, and static CPU buffer eviction via `BufferAttribute.onUpload`.
- **Procedural 3D assets (`blender/`)** — every GLB model and baked AO/curvature mask in `public/models/` is generated from Python (`bpy`) scripts with no stock assets.

## Run Locally

Requires **Node.js 22.12+** (or 24 LTS).

```sh
git clone https://github.com/madhurMongia/portfolio.git
cd portfolio
npm ci
npm run dev
```

Useful scripts:

```sh
npm test          # simulation & shell unit tests (Vitest)
npm run build     # TypeScript typecheck + production Vite build to dist/
npm run preview   # serve the production build locally
```

## Project Layout

- `index.html` — complete static content and semantic document structure.
- `src/world/` — WebGL2 renderer, camera spline, fused post-processing (`post.ts`), finish shader (`finish.ts`), and station object modules (`objects/`).
- `src/scroll-engine.ts` — bespoke clock, tweens, timelines, and scroll triggers.
- `src/motion.ts`, `src/stage.ts` — scroll choreography, shutter cuts, smooth scroll (`lenis`), and progressive boot.
- `src/sim.ts`, `src/console.ts` — deterministic circuit-breaker & outbox simulation and interactive UI.
- `src/shell.ts` — interactive terminal overlay (`/`).
- `blender/` — procedural Blender (`bpy`) generators and GLB verification (`blender/README.md`).

## License

Code is licensed under the [MIT License](LICENSE). Third-party attributions and font licenses are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
