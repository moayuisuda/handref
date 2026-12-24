import { create, globals } from 'webgpu';

/** 测试里的显卡：Node 没有 WebGPU，由 webgpu 包（Chrome 用的 Dawn）提供，跑的是与浏览器中相同的着色器 */
export const instance = create([]);
// 挂在全局上：被垃圾回收后由它得到的设备随之失效，进程直接崩溃
Object.assign(globalThis, globals, { webgpuInstance: instance });
