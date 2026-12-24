import { buildDollAsset } from './dollBody';
import type { HandAsset } from './HandAsset';
import { buildPlanarAsset } from './planarBody';
import { buildRealisticAsset } from './realisticBody';

/** 手模类型：真人皮肤网格、BJD 球关节人偶，或按体块着色的块面手 */
export const HAND_STYLES = ['realistic', 'doll', 'planar'] as const;
export type HandStyle = (typeof HAND_STYLES)[number];

/** 各种显示网格均从原始手模派生。 */
const BUILDERS: Record<HandStyle, (base: HandAsset) => HandAsset> = {
  realistic: buildRealisticAsset,
  doll: buildDollAsset,
  planar: buildPlanarAsset,
};

/**
 * 各类型的手模首次用到时生成并缓存。
 * 所有手模共用同一套骨架，姿态数据（HandPose）通用。
 */
export class HandBodies {
  private readonly cache = new Map<HandStyle, HandAsset>();

  constructor(private readonly base: HandAsset) {}

  get(style: HandStyle): HandAsset {
    let asset = this.cache.get(style);
    if (!asset) {
      asset = BUILDERS[style](this.base);
      this.cache.set(style, asset);
    }
    return asset;
  }
}
