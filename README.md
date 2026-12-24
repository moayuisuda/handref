# <img src="public/apple-touch-icon.png" width="44" height="44" alt=""> HandRef

HandRef is a drawing reference for hands and clothing that runs in a browser or offline on the desktop. Pose a hand, study how fabric settles around a joint, or freeze a moving scene and draw it from several angles.

[Open HandRef](https://handref.top/) · [Evaluation guide](bench/README.md) · [Models and datasets](docs/assets.md)

![HandRef showing the realistic hand model and pose controls](public/og-image.png)

## What you can do

| Subject | Controls |
| --- | --- |
| Hands | Pose one or two hands with presets, joint controls, or a camera. Switch between realistic, ball-jointed, and faceted models. |
| Upper body | Fit a shirt, belted coat, or down jacket. Change the shirt fit, switch sleeve length, and undo individual buttons. |
| Lower body | Study a pleated skirt, long skirt, or trousers while standing, sitting, squatting, or kneeling. Adjust the pleated skirt length and wind. |

Orbit the model, move the light, and compare shaded, two-tone, and line art views. Drag fabric directly, let it settle, and save named garment poses locally. The browser and desktop app keep separate saves. Clearing site data removes the corresponding saves.

<p>
  <img src="docs/images/shirt.png" width="49%" alt="Shirt fit, sleeve length, and buttons">
  <img src="docs/images/pleated-skirt.png" width="49%" alt="Pleated skirt with length, fabric, and wind controls">
</p>

## Run locally

Use **Node.js 24** and npm. Run these commands from the repository root.

```sh
npm ci
npm run dev
```

Open [localhost:5173](http://localhost:5173/) or the URL printed by Vite. The interface follows the browser language. Use [English](http://localhost:5173/?lang=en), [日本語](http://localhost:5173/?lang=ja), or [简体中文](http://localhost:5173/?lang=zh) to override it.

The app includes the models and precomputed fitting data it needs. Running it requires no API keys, training jobs, or separate dataset downloads.

| Feature | Requirements |
| --- | --- |
| 3D viewer and hand presets | A browser with WebGL 2 |
| Camera tracking | Camera permission on localhost or HTTPS. MediaPipe processes frames locally. |
| Garment simulation | A WebGPU adapter available to a worker. HandRef tries high-performance, default, and compatibility adapters in turn. |

Compatibility mode still uses WebGPU. If the browser exposes `navigator.gpu` but returns no adapter, clothing is unavailable. Hand posing remains usable.

## Offline desktop app

The Electron app includes the same viewer, models, fonts, MediaPipe runtime, and WebGPU cloth worker as the web build. Hand posing, camera tracking, garment simulation, and saves work offline. Links to external sites open in your default browser. Clothing still requires a working WebGPU adapter.

From the repository root, after the initial `npm ci`:

```sh
npm ci --prefix desktop
npm run build
npm --prefix desktop start
```

Rebuild after changing the web app. Run `npm --prefix desktop test` on a GPU-equipped desktop to check offline startup, MediaPipe detection on the bundled test image, garment motion, and saved poses. The test uses a temporary profile and stops before camera capture.

Run `npm --prefix desktop run package` to create a local build for the host platform in `desktop/out/`. Packaging requires internet access for the build tools. The macOS images are ad hoc signed and have no Apple notarization. The Windows portable executable is unsigned.

Maintainers can run **Desktop release** from `main` in GitHub Actions. It builds Windows x64 and macOS for Apple silicon and Intel, then creates a draft release with SHA-256 checksums. Update the version in `desktop/package.json` and its lockfile before a new release. Review the packages on each platform before publishing the draft.

## Build and verify

```sh
npm run build
npm run preview
```

The build type-checks the application and writes a static site to `dist/`. Serve that directory at the host root. The worker, fonts, models, MediaPipe runtime, and license notices ship with the site. Serve `.gzip` assets as files without automatic decompression. The browser benchmark pages are available only on the development server.

| Command | Scope |
| --- | --- |
| `npm run typecheck` | Strict TypeScript checks for `src/` |
| `npm run typecheck:tools` | Strict TypeScript checks for tests, benchmarks, build scripts, and Vite configuration. The AssemblyScript kernel is compiled separately. |
| `npm run test:tracking` | Landmark mapping, pose fitting, and hand controller regressions |
| `npm run test:site` | Built pages, asset references, runtime files, and cache rules |
| `npm run test:cloth` | Garment construction, multi-frame simulation, and worker behavior on a local GPU |
| `npm test` | Full regression suite, including GPU tests |

Tracking tests run without a camera. Cases that require [local recordings or held-out poses](bench/README.md) run only when their input files are present. Both trained hand models ship with the app.

The cloth tests run the application’s WGSL shaders through Dawn in Node.js. Run them on a machine with a working WebGPU adapter. The optional CPU benchmark has its own installation and runs separately.

## Evaluation

Choose a method based on what you want to measure.

| Question | Method | Evidence |
| --- | --- | --- |
| Can the tracker recover a known pose? | [Rendered poses](bench/README.md#rendered-poses) | Joint angles, fingertip positions, orientation, and two-hand contact |
| Why does a finger jump in a particular sequence? | [Recording replay](bench/README.md#recording-replay) | Timestamped landmarks and reconstructed poses |
| How close is the fit to a real hand? | [FreiHAND evaluation](bench/README.md#freihand-evaluation) | Predicted joints against annotated 3D positions |
| Which finger appears in front? | [Occlusion experiments](bench/occlusion/README.md) | Depth ordering at overlapping finger segments |
| Does cloth still behave correctly after a change? | [Cloth regressions](bench/README.md#cloth-regressions) | Stretch, collision, settling, wind, and interaction checks |
| How much do selected constraints cost? | [CPU and WebGPU benchmark](bench/cpu/README.md) | Matched inputs, numerical differences, median and p95 timings |

## Project layout

| Directory | Responsibility |
| --- | --- |
| [src/app](src/app) · [src/ui](src/ui) · [src/i18n](src/i18n) | Scene controllers, interactions, and translations |
| [src/hand](src/hand) · [src/tracking](src/tracking) | Hand rigs, skinning, MediaPipe observations, and pose fitting |
| [src/torso](src/torso) · [src/garment](src/garment) | Body geometry, garment patterns, worker, and WebGPU solver |
| [src/render](src/render) · [src/math](src/math) | Camera, lighting, shading, geometry, and fitting utilities |
| [public](public) · [scripts](scripts) | Static assets, build tooling, and offline generation |
| [desktop](desktop) | Electron entry point, offline resource serving, packaging, and GPU checks |
| [test](test) · [bench](bench) | Regression tests, recording replay, evaluation tools, and experiments |

## License

Copyright © 2026 moayuisuda. HandRef’s original code is available under the [Apache License 2.0 with the Commons Clause 1.0](LICENSE).

You may use, modify, and share the code under these terms. You may not sell HandRef or charge for a product or service whose value comes entirely or substantially from HandRef’s functionality. This includes repackaged apps and paid access to hosted copies. You do not have to publish your changes. If you redistribute the software, retain the required notices, include the full license and Commons Clause, and identify modified files.

Third-party libraries, models, and datasets have separate terms. InterHand2.6M restricts commercial use, and FreiHAND is for research only. The code license grants no additional rights to the bundled data or trained models. Review [models, datasets, and acknowledgments](docs/assets.md) before using or distributing them.
