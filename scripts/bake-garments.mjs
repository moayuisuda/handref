// 离线算出每件衣服站好、摆好几个姿势的布形（src/garment/baked/），需要 WebGPU 显卡。说明见 src/garment/baked.ts。
import { loadConfigFromFile, runnerImport } from 'vite';

// runnerImport 不读项目的配置，哪些文件算资源要传给它
const { config: { assetsInclude } } = await loadConfigFromFile({ command: 'serve', mode: 'development' });
const { module } = await runnerImport('/bench/baked.ts', { assetsInclude });
await module.bakeGarments(process.argv[2]);
// Dawn 的设备一直开着，进程不会自己结束
process.exit();
