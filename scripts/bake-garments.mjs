// 离线算出每件衣服站好、摆好几个姿势的布形（src/garment/baked/），需要 WebGPU 显卡。说明见 src/garment/baked.ts。
import { runnerImport } from 'vite';

const { module } = await runnerImport('/bench/baked.ts');
await module.bakeGarments(process.argv[2]);
// Dawn 的设备一直开着，进程不会自己结束
process.exit();
