import { DoubleSide, FrontSide, type Material, type Texture, type PerspectiveCamera, type Scene, type WebGLRenderer } from 'three';
import type { AppState } from '../state';
import { LineArtPass } from './LineArtPass';
import type { GarmentMaterials } from '../garment/DressedForm';
import { BELT_FINISH } from '../garment/garments';
import { DRESS_FORM_FINISH } from '../torso/dressForm';
import { createFabricMaterial, createNotanMaterial, createSkinMaterial, createToonMaterial, finishFabric, type FabricFinish } from './materials';

type ShadingState = AppState['shading'];

/**
 * 主体表面的类型：皮肤（真人手、BJD 手）；体块（块面手，按体块着顶点色）；布料（衣服与人台，各自的顶点色与质感，衣服的缝线贴图）。
 * 衣服是开口的单层曲面，领口、袖口里能看到它的背面，布料双面渲染；但阴影贴图只画正面：
 * 布料两层之间（袖子的内外侧、褶子的两面）只隔几毫米，双面画进阴影贴图时深度偏移分不开它们，外层会被内层「遮住」出现大块暗斑
 */
export type SurfaceLook = 'skin' | 'blocks' | { fabric: FabricFinish; seams: Texture };

/**
 * 着色系统：决定手的材质，以及每帧走普通渲染还是线稿后处理。
 * 材质按需创建并缓存，切换模式时只替换引用。
 */
export class Shading {
  private readonly lineArt = new LineArtPass();
  private readonly skin = createSkinMaterial('#f1c7a8');
  private readonly toon = { 2: createToonMaterial(2), 3: createToonMaterial(3) } as const;
  private readonly notanThreshold = { value: 0 };
  private readonly notan = createNotanMaterial(this.notanThreshold);
  private readonly fabric = createFabricMaterial(DRESS_FORM_FINISH);
  private readonly belt = createFabricMaterial(BELT_FINISH);
  private readonly form = createFabricMaterial(DRESS_FORM_FINISH);
  private state!: ShadingState;
  private look: SurfaceLook = 'skin';

  /**
   * 顶点色与材质底色相乘：体块的皮肤底色取白色以显示体块本来的颜色；线稿下叠加的明暗也带上体块、衣服的颜色；
   * 二分阴影只看明暗，不显示颜色。
   */
  apply(state: ShadingState, look: SurfaceLook): void {
    this.state = state;
    this.look = look;
    this.notanThreshold.value = state.notanThreshold;
    this.skin.color.set(look === 'blocks' ? '#ffffff' : state.skinTone);
    const colored = look !== 'skin';
    const fabric = typeof look === 'object';
    if (fabric) {
      finishFabric(this.fabric, look.fabric, look.seams);
      finishFabric(this.belt, BELT_FINISH, look.seams);
    }
    const side = fabric ? DoubleSide : FrontSide;
    const configure = (material: Material, vertexColors: boolean) => {
      if (material.vertexColors === vertexColors && material.side === side) return;
      material.vertexColors = vertexColors;
      material.side = side;
      material.shadowSide = FrontSide;
      material.needsUpdate = true;
    };
    for (const material of [this.skin, this.toon[2], this.toon[3]]) configure(material, colored);
    configure(this.notan, false);
    configure(this.fabric, true);
    configure(this.belt, true);
    configure(this.form, true);
  }

  /** 当前模式下主体（手、衣服）应使用的材质 */
  get material(): Material {
    return this.materialFor(this.state);
  }

  /** 衣服、皮带、人台的材质：写实模式下各是各的质感，其他模式都相同 */
  get garmentMaterials(): GarmentMaterials {
    const { material } = this;
    return this.state.mode === 'skin' ? { cloth: material, belt: this.belt, form: this.form } : { cloth: material, belt: material, form: material };
  }

  /** 线稿模式下背景应为纸色；其他模式由用户选择的背景决定 */
  get usesPaper(): boolean {
    return this.state.mode === 'lineart';
  }

  render(renderer: WebGLRenderer, scene: Scene, camera: PerspectiveCamera): void {
    const { mode, lineWidth, lineThreshold, lineShade } = this.state;
    if (mode === 'lineart') {
      this.lineArt.render(renderer, scene, camera, { width: lineWidth, threshold: lineThreshold, shade: lineShade, fabric: typeof this.look === 'object' });
    } else {
      renderer.render(scene, camera);
    }
  }

  private materialFor({ mode, toonSteps }: ShadingState): Material {
    switch (mode) {
      case 'skin':
        return typeof this.look === 'object' ? this.fabric : this.skin;
      case 'notan':
        return this.notan;
      // 线稿模式下的材质只用于「叠加明暗」的底色
      case 'lineart':
        return this.toon[toonSteps];
    }
  }
}
