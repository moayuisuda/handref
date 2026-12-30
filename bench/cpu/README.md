# Cloth constraint benchmark

This experiment compares a single-threaded WebAssembly SIMD implementation with WebGPU on the same pleated skirt snapshots. The implementation here is hand-written and runs only in this benchmark. The application uses WebGPU, or its shaders compiled to WebAssembly by [src/garment/cpu](../../src/garment/cpu).

## Run

Use Node.js 24 and a local WebGPU adapter accessible to Dawn. Install the app dependencies first with `npm ci`. Run the following from the repository root.

```sh
npm ci --prefix bench/cpu
npm --prefix bench/cpu run bench
```

The command builds the AssemblyScript module, captures inputs from the live solver, and checks numerical agreement. If the check passes, it generates `bench/cpu/dist/HandRef-CPU.html`. That file includes the snapshots, reference positions, and WASM module. Copy it to another device to time the CPU path in a worker. The browser needs WASM SIMD, module workers, and gzip decompression.

To reuse the local snapshots and compiled module, run `npm --prefix bench/cpu run offline`. Both files live in `bench/cpu/node_modules/`. Reinstalling dependencies clears them.

## Protocol

[The capture test](pilot.test.ts) moves the pleated skirt from standing to a side-seated pose. It samples the first frame, the first frame past halfway, and arrival. Each snapshot contains the inputs to the last substep, including positions, predicted motion, contact pairs, and material parameters.

Both implementations replay stretch, bending, reverse stretch, contact distance, layer following, displacement limits, eight separation passes, and seat projection. The benchmark compares per-vertex positions, contact distances, and compression decisions. After changing buffer layouts, iteration counts, or contact parameters, check [the replay implementation](replay.ts) and capture new inputs.

## Reading the timings

Each timed group replays the same snapshot ten times, resetting inputs between iterations. The first pass uses 16 layer-following iterations and subsequent passes use four. The benchmark warms up for four groups and reports the median and p95 over 15 measured groups, in milliseconds.

| Output | Included work |
| --- | --- |
| `cpu` | Constraint replay including in-memory resets |
| `gpu` | Equivalent GPU work including command encoding, submission, and waiting for the queue |
| `push` | CPU time spent on separation within the replay |
| `fullWebGPU` | Separately timed application simulation steps through settling, including surface updates |

Compilation, allocation, and downloading snapshots are outside the replay timings. The isolated comparison excludes contact search, motion integration, body projection, untangling, velocity updates, and rendering. It cannot predict application frame rate or long-term stability.

## Numerical check

The capture test requires identical compressed-contact masks and a maximum component error below 0.00001 m. A failed check stops the run before it writes new snapshots. A previous offline report may still exist.

At a pinned seam, a single free vertex with a small contact weight can amplify rounding errors. For a total free weight of `t` below one, the seam can open by at most `t² × layer spacing`. Both solvers attenuate the response only when this bound falls below one fixed-point displacement unit (10 nm).

On an Apple M3, replaying the same side-seated input from frame 44 reduced the maximum position difference from 0.0344 mm to 0.00020 mm after eight separation passes. The compression masks matched. A fresh run captures new inputs as the simulation advances, so the error can differ from this fixed-input comparison.
