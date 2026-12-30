import { ClothGpu } from '../src/garment/clothGpu';
import { instance } from './webgpu';

/** 布料测试用的设备。CLOTH_DEVICE=cpu 时改由 CPU 运行同样的着色器，与没有 WebGPU 的浏览器相同 */
export const gpu = process.env.CLOTH_DEVICE === 'cpu' ? await ClothGpu.openCpu() : await ClothGpu.open(instance);
