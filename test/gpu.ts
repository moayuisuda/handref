import { ClothGpu } from '../src/garment/clothGpu';
import { instance } from './webgpu';

export const gpu = await ClothGpu.open(instance);
