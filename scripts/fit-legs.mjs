// 离线生成下半身人台：用 Vite 的模块运行器在 Node 中执行 bench/legs.ts（可直接引用 src 下的 TypeScript 模块）。
// 需要先准备 bench/data/makehuman/，见 bench/legs.ts。
import { runnerImport } from 'vite';

const { module } = await runnerImport('/bench/legs.ts');
await module.generate();
