import { writeFileSync } from 'node:fs';
import { orderSamples, trainOrderModel } from './orderPrior';

const root = process.argv[1];
if (!root) throw new Error('请指定含 whole-detections 的训练数据目录');
const samples = orderSamples(root);
writeFileSync('src/tracking/occlusion/orderModel.json', JSON.stringify(trainOrderModel(samples)) + '\n');
console.log('已导出遮挡参考向量', samples.length);
