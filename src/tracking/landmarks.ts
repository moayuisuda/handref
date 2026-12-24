import { Vector3, type Quaternion } from 'three';
import type { RestRig } from '../hand/HandAsset';
import { LANDMARK_JOINTS, LANDMARK_PARENT } from '../hand/skeleton';

/**
 * 模型上的 MediaPipe 关键点。MediaPipe 的关键点与骨架关节并不重合：手腕点在腕横纹处，比手腕关节靠近手指约 18mm；
 * 指根点比近节指骨起点再往远端 6~10mm。若直接用关节位置拟合，画面中的手掌显得比模型短，
 * 拟合器只能把它解释成手掌倾斜（约 25°，大小随视角变化，两只手各偏各的，双手对称的姿势还原出来也不对称）。
 *
 * 每个关键点 = 对应关节（LANDMARK_JOINTS）+ 该关节自身坐标系中的固定偏移（毫米，−Z 沿骨骼指向远端、+Y 手背）。
 * 偏移由 bench/landmarkCalibration.ts（calibrate.html）标定：多种手型、多个视角渲染模型交给 MediaPipe 识别，按画面误差做最小二乘，
 * 关键点的画面误差由 11~23mm 降到 5~8mm（余下的是识别噪声）。
 *
 * 四指指尖（8、12、16、20）的掌背方向（Y）另按真实录制修正：渲染图上标定的指尖点偏手背，模型手指伸直时，
 * 关键点在远端指间关节处反折 15~25°；而真实伸直的手指（剪刀手的食指、中指，指向的食指，伸出的小指），
 * MediaPipe 给出的反折只有 2~12°，中位约 7°。照渲染的标定，真实伸直的手指在拟合中都要屈曲远端指间关节 10~17° 才对得上，
 * 看起来就是弯的。所以把指尖点往掌侧移 2~4mm，使模型伸直时该处反折 7°（与真实一致）；近端指间关节处两者一致，不改。
 * 重新标定（bench/landmarkCalibration.ts）后须保留此修正，test/landmarks.test.ts 检查。
 */
const OFFSETS_MM: readonly (readonly [number, number, number])[] = [
  [3.5, -2.7, -18.4],
  [0.5, -1.9, -6.9], [2.0, 2.1, -3.6], [-0.0, -1.4, 6.0], [0.8, -0.8, -0.4],
  [1.6, 1.8, -10.2], [0.5, -2.1, 0.2], [0.2, -1.3, 2.5], [-0.2, -1.4, -1.4],
  [-0.8, -3.1, -7.6], [0.3, -2.4, -0.5], [-0.1, -2.1, 2.9], [-0.2, -3.4, -1.6],
  [-2.2, -1.7, -6.1], [-1.8, -3.8, -1.0], [-1.9, -4.4, 1.9], [-1.1, -3.8, 0.1],
  [-3.5, 1.4, -6.5], [-0.4, -3.0, -0.7], [-1.9, -3.6, 0.8], [-2.1, -3.1, 1.2],
];

const OFFSETS = OFFSETS_MM.map(([x, y, z]) => new Vector3(x, y, z).multiplyScalar(0.001));

/** 指根一排的深度参照（关键点下标）：中指根参照食指根，无名指根参照中指根，小指根参照无名指根 */
const KNUCKLE_REFERENCE: Readonly<Record<number, number>> = { 9: 5, 13: 9, 17: 13 };

/**
 * 深度的参照关键点：拟合时每个关键点的深度不与手腕比，而与它的参照点比（两点的深度差）。
 * MediaPipe 的深度误差是成片偏的：沿手指整根一起偏，指根一排也一起偏。标定（calibrate.html 的「深度噪声」）中，
 * 指尖相对手腕的深度误差达 20~30mm，指根相对手腕约 15mm；而相对沿手指的上一个关键点只有 5~10mm，相邻两个指根之间只有 4~5mm。
 * 所以手指沿 LANDMARK_PARENT 参照上一个关键点；指根一排以食指根为准（相对手腕），其余指根依次参照相邻的前一个指根。
 * 若各指根都只参照手腕，相邻手指谁前谁后的误差（经两条互相独立的链）被当作 20mm 以上，实际只有 4~12mm：
 * 拟合器可以随意让四指前后错开、整个手掌绕长轴滚转，并拢的手指被还原成扇形张开、指间有缝。拇指仍参照手腕：
 * 它相对食指的深度误差（手型齐全时约 25mm，拇指完全露在外面时也有约 20mm）不比相对手腕小。手腕没有参照。
 * 参照点的下标总比自己小：按下标顺序即可沿参照点逐个累积。
 */
export const DEPTH_REFERENCE: readonly number[] = LANDMARK_PARENT.map((parent, i) => KNUCKLE_REFERENCE[i] ?? parent);

/**
 * 各关键点的观测噪声（毫米）：[画面每轴, 深度]，即拟合时各关键点残差的尺度（最大后验估计中观测的标准差）。
 * 同样由 calibrate.html 标定：按上述偏移与深度尺度换算后，取误差的稳健标准差（不受识别出错的离群点影响）。
 * 画面误差各点都在 3~6mm。深度为相对参照点（DEPTH_REFERENCE）的深度差的误差：沿手指 5~10mm，手指各节在深度上的弯曲因此可信；
 * 相邻指根之间 4~5mm，四指的前后关系与手掌的滚转因此可信。手腕没有深度残差。
 *
 * 食指根（5）例外，深度噪声取标定值 15.9 的一半。它决定手掌前后倾斜多少，按标定值几乎不受约束：拇指贴着手掌时，
 * 拟合会把手掌连同食指根往后倾，让拇指显得翘在掌前。这是按真实录制定的取舍，不是更准的标定：
 * 大角度侧拍的照片里（FreiHAND）该点的误差比 15.9 还大，但减半后那里的总误差不变（11.5mm → 11.6mm）。
 *
 * 拇指（1~4）的深度噪声同样取标定值的一半：正面看，拇指贴着手掌与翘在掌前在画面上几乎一样，按标定值，
 * MediaPipe 说它离掌面 16mm、拟合成 54mm 也几乎不扣分。同为按真实录制定的取舍，FreiHAND 上拇指误差 13.9mm → 14.0mm。
 */
const NOISE_MM: readonly (readonly [number, number])[] = [
  [5.2, 0.0],
  [5.0, 4.05], [4.2, 4.85], [3.6, 4.65], [3.6, 5.05],
  [3.7, 8.0], [3.1, 8.7], [3.1, 5.0], [4.0, 5.7],
  [3.1, 3.9], [3.4, 8.6], [3.8, 5.0], [4.5, 5.9],
  [4.1, 4.7], [3.9, 9.2], [4.6, 6.1], [4.9, 5.8],
  [5.2, 4.4], [4.4, 7.5], [4.7, 5.3], [5.7, 5.5],
];

/** 各关键点的观测噪声（米） */
export const LANDMARK_NOISE: readonly { plane: number; depth: number }[] = NOISE_MM.map(([plane, depth]) => ({ plane: plane / 1000, depth: depth / 1000 }));


/** 由各关节的朝向与位置（同一坐标系）求 21 个关键点的位置，写入 out */
export function landmarkPositions(jointQ: readonly Quaternion[], jointP: readonly Vector3[], out: Vector3[]): Vector3[] {
  LANDMARK_JOINTS.forEach((j, i) => out[i].copy(OFFSETS[i]).applyQuaternion(jointQ[j]).add(jointP[j]));
  return out;
}

/** 静止姿态下的关键点（手部空间） */
export const restLandmarks = (rig: RestRig): Vector3[] =>
  landmarkPositions(rig.quaternions, rig.positions, LANDMARK_JOINTS.map(() => new Vector3()));
