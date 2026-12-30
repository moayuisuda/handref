# <img src="docs/images/handref.png" width="44" height="44" alt=""> HandRef

HandRef is a drawing reference for hands and clothing that runs in a browser or offline on the desktop and Android. Pose a hand, study how fabric settles around a joint, or freeze a moving scene and draw it from several angles.

[Open HandRef](https://handref.top/) · [Evaluation guide](bench/README.md) · [Models and datasets](docs/assets.md)

![HandRef showing the realistic hand model and pose controls](public/og-image.png)

## What you can do

| Subject | Controls |
| --- | --- |
| Hands | Pose one or two hands with presets, joint controls, or a camera. Switch between realistic, ball-jointed, and faceted models. |
| Upper body | Fit a shirt, belted coat, or down jacket. Change the shirt fit, adjust the sleeves from full length to sleeveless, and undo individual buttons. Add wind from any side. |
| Lower body | Study a pleated skirt, long skirt, trousers, or yukata skirt while standing, sitting, squatting, or kneeling. Adjust the pleated skirt length and wind. |
| Outfits | Dress a full-length figure in a yukata or a daxiushan (an open wide-sleeved robe). Stand, bow, reach, twist, or sit, then fine-tune the arms, waist, and legs. |

Orbit the model, move the light, and compare shaded, two-tone, and line art views. Turn on see-through clothing to check how the fabric sits on the body. Drag fabric directly, let it settle, and save named garment poses locally. The browser and desktop app keep separate saves. Clearing site data removes the corresponding saves.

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
| Garment simulation | WebGPU, or WebAssembly SIMD where WebGPU is unavailable. HandRef tries high-performance, default, and compatibility adapters in turn, then the CPU. |

Without a usable adapter, [src/garment/cpu](src/garment/cpu) compiles the same WGSL shaders to WebAssembly and runs them on up to four CPU threads. Threads need the cross-origin isolation headers from [vite.config.ts](vite.config.ts); where the page is not isolated, as in the Android and desktop apps, one thread does the work. Folds match the GPU, but clothing moves slower, so these devices start at the Performance detail setting. Add `?cpu` to the address to see this mode on a machine that has WebGPU.

## Offline desktop app

HandRef bundles the viewer, models, fonts, MediaPipe runtime, and cloth worker in a Tauri app. It runs offline using WKWebView on macOS or Edge WebView2 on Windows. Install the [WebView2 Runtime](https://developer.microsoft.com/microsoft-edge/webview2/) before going offline if it is missing. Clothing runs fastest with WebGPU, which on Mac needs WebKit 26 or later.

The window title and About page show the installed desktop version. When online, the app checks GitHub for a newer stable release at startup or when it regains focus, at most once a day after a successful check. Dismissing the prompt silences that release for seven days. Updates are installed manually. The viewer and local saves work without a connection.

When online, each launch of the desktop or Android app also loads the empty page [public/app](public/app/index.html) from handref.top in a hidden frame. Cloudflare Web Analytics counts it like any other page of the site. In the dashboard, filter by the path `/app/` and read the operating systems to see launches per app. Offline launches are not counted.

## Error log

When clothing, the camera, or loading fails, the website and apps send the error and its environment (version, browser, system, device model, and graphics adapter) to [functions/api/errors.js](functions/api/errors.js). This Cloudflare Pages Function saves it to a D1 database. The same error in the same environment takes one row with a count. Only the production site and packaged apps are accepted, so local development and previews are not recorded.

To set up a new site, create a D1 database named `handref-errors`, run [functions/schema.sql](functions/schema.sql) on it, and set its ID as the repository variable `CLOUDFLARE_D1_ID`.

The desktop app keeps its own local saves. Poses saved on the website or in the previous Electron app remain in their original profiles. Switching to Tauri does not transfer them.

Install stable Rust and the [Tauri prerequisites](https://v2.tauri.app/start/prerequisites/) for your platform. From the repository root, after the initial `npm ci`, run

```sh
npm ci --prefix desktop
npm run build
npm --prefix desktop start
```

Rebuild after changing the web app. Run `npm --prefix desktop test` on a GPU-equipped desktop to check startup, MediaPipe detection on a bundled image, garment motion, PNG export, and reopening a saved pose after a restart. The test uses a separate WebView profile and calls the model self-test directly without starting the camera.

Run `npm --prefix desktop run package` to create a local build for the host platform in `desktop/out/`. Packaging requires internet access for the build tools. The macOS images are ad hoc signed and have no Apple notarization. The Windows portable executable is unsigned.

Maintainers can run **Desktop release** from `main` in GitHub Actions. It builds Windows x64 and macOS for Apple silicon and Intel, then creates a draft release with SHA-256 checksums. Update the version in `desktop/Cargo.toml` and refresh `desktop/Cargo.lock` before a new release. Review the packages on each platform before publishing the draft.

## Android app

[Download the latest APK](https://github.com/moayuisuda/handref/releases/latest/download/HandRef-android.apk). It requires Android 10 or later. Clothing runs fastest with an up-to-date Android System WebView that provides WebGPU, which most devices do from Android 12.

The app in `mobile/` wraps the same `dist/` with Capacitor and runs offline. It saves captures to Pictures/HandRef and keeps its own local saves. Its version comes from `desktop/Cargo.toml`, and it uses the same update check as the desktop app, but its update link downloads the new APK through the proxy below.

Install the Android SDK (platform 36) and JDK 21, then set `ANDROID_HOME`. From the repository root, run

```sh
npm ci --prefix mobile
npm run build
npm --prefix mobile run debug
```

To build a release, create `mobile/android/keystore.properties` with `storeFile`, `storePassword`, `keyAlias`, and `keyPassword`, then run `npm --prefix mobile run package`. The signed APK goes to `mobile/out/`. Keep the key and its passwords out of the repository and back them up. Android rejects an update signed with a different key.

The About page links to the APK of its own version through an Xget proxy, because direct GitHub downloads are slow in mainland China. The version in the address keeps a download resumed after a release from joining two different APKs. Every release needs an APK, and must be published before the site is deployed. Before publishing the desktop draft, download its `SHA256SUMS`, append the checksum of `HandRef-android.apk`, and upload both files to the draft.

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
| `npm --prefix desktop run icons -- --web` | Regenerate the browser, home screen, README, and desktop icons from `public/favicon.png` after installing desktop dependencies |
| `npm run test:cloth` | Garment construction, multi-frame simulation, and worker behavior on a local GPU |
| `npm test` | Full regression suite, including GPU tests |

Tracking tests run without a camera. Cases that require [local recordings or held-out poses](bench/README.md) run only when their input files are present. Both trained hand models ship with the app.

The cloth tests run the application’s WGSL shaders through Dawn in Node.js. Run them on a machine with a working WebGPU adapter. Set `CLOTH_DEVICE=cpu` to run the garment tests on the CPU device instead. The optional CPU benchmark has its own installation and runs separately.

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
| [src/torso](src/torso) · [src/garment](src/garment) | Body geometry, garment patterns, worker, and WebGPU solver with its CPU device |
| [src/render](src/render) · [src/math](src/math) | Camera, lighting, shading, geometry, and fitting utilities |
| [public](public) · [scripts](scripts) | Static assets, build tooling, and offline generation |
| [desktop](desktop) | Tauri entry point, embedded resources, packaging, and GPU checks |
| [mobile](mobile) | Capacitor configuration, Android project, and APK packaging |
| [test](test) · [bench](bench) | Regression tests, recording replay, evaluation tools, and experiments |

## License

Copyright © 2026 moayuisuda. HandRef’s original code is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for attribution.

Third-party libraries, models, and datasets have separate terms. InterHand2.6M restricts commercial use, and FreiHAND is for research only. The code license grants no additional rights to the bundled data or trained models. Review [models, datasets, and acknowledgments](docs/assets.md) before using or distributing them.
