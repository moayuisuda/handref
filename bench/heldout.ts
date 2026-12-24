// 训练脚本在本地生成留出集。浏览器基准和 Vitest 共用同一个可选输入。
const [data] = Object.values(import.meta.glob<{ poses: number[][] }>('./data/heldout-poses.json', {
  eager: true,
  import: 'default',
}));

if (data !== undefined && (!Array.isArray(data.poses) || !data.poses.length)) {
  throw new Error('Invalid pose set in bench/data/heldout-poses.json');
}
export const heldoutPoses = data?.poses ?? [];
