# Working on HandRef

HandRef is a Vite and TypeScript application. The browser, Tauri app, and Android app share the same build, models, shaders, and physics. Keep platform integration in `desktop/` and `mobile/` and use the existing UI controls and locale tables.

## Development

- Use Node.js 24 and `npm ci`. See [the README](README.md) for setup, desktop packaging, and evaluation commands.
- Reproduce a bug before editing. Use measurements or a controlled comparison to explain the failure, then cover the behavior with a regression test.
- Keep one source of truth for each feature. Document non-obvious constraints and keep changes focused.
- Garment folds must emerge from the pattern, forces, material properties, and contacts. Do not sculpt folds with pose-specific offsets, local forces, or arbitrary changes to pattern dimensions.
- Keep training inputs, personal recordings, and evaluation datasets outside the repository. Follow [the asset notes](docs/assets.md) and preserve attribution when changing assets.

## Verification and releases

- Before timing cloth on the GPU, check for concurrent HandRef Vitest runs and benchmarks. Stop conflicting runs directly after verifying their project and process tree, then confirm they exited. Leave unrelated processes alone. Discard measurements taken under contention and rerun the comparison serially.
- While iterating, run only the affected test file, such as `npx vitest run test/garment/sleeves`, and narrow it with `-t` when possible. Run `npm run test:cloth` once the change is settled, not after every edit.
- Vitest runs files in parallel but the tests within a file one by one. Add garment tests to the matching file in `test/garment/`, and split a file that becomes the slowest. Dress garments through `standUp` so that a file simulates each standing shape once.
- Before handing over a change, run `npm run typecheck:tools`, `npm run build`, and the tests for the affected features. Run GPU tests and benchmarks locally on supported hardware. Follow [the evaluation guide](bench/README.md) for data requirements.
- Before a release, run the full test suite on a WebGPU machine. Check the viewer, upper and lower garments, and relevant benchmarks. For browser checks use an existing signed-in browser. Obtain permission before using a camera.
- Check desktop packages with networking disabled. Verify that the worker advances real cloth frames and saved poses survive a restart.
- Keep credentials, deployment policy, and operator-specific files outside the repository. Review the diff, branch, commit, and working tree before publishing. Release only reviewed changes from a clean, synchronized `main`.
- Obtain explicit approval before publishing previews, production builds, or releases. Preview approval covers only the preview. Verify published assets against the build, report the revision and verification results, and keep a rollback path.
