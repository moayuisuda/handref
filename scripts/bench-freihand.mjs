// FreiHAND 真值基准：用 Vite 的模块运行器在 Node 中执行 bench/freihandEval.ts（可直接引用 src 下的 TypeScript 模块）。
// 需要先准备 bench/data/freihand/ 并在浏览器里跑 freihand.html 识别，见 README。
import { runnerImport } from 'vite';

await runnerImport('/bench/freihandEval.ts');
