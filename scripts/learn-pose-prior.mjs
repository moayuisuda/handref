// 离线学习拟合用的姿态先验：用 Vite 的模块运行器在 Node 中执行 bench/posePrior.ts（可直接引用 src 下的 TypeScript 模块）。
// 需要先准备 InterHand 和 FreiHAND 两份本地输入，格式见 bench/README.md。
import { runnerImport } from 'vite';

await runnerImport('/bench/posePrior.ts');
