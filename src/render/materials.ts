import {
  Color,
  DataTexture,
  MeshLambertMaterial,
  MeshPhysicalMaterial,
  MeshToonMaterial,
  NearestFilter,
  RedFormat,
  type IUniform,
  type Texture,
} from 'three';

/**
 * 皮肤材质：物理材质 + 次表面散射近似。
 * 在每个直射光的计算之后额外叠加两项：
 *   - 包裹漫反射（wrap lighting）减去普通漫反射：只在明暗交界线附近产生偏红的柔和过渡，
 *     这是皮肤区别于石膏最重要的视觉特征；
 *   - 背光透射：光从手指背后照来时边缘透出的暖色（逆光下指缝、指尖发红）。
 */
export function createSkinMaterial(tone: string): MeshPhysicalMaterial {
  const material = new MeshPhysicalMaterial({
    color: tone,
    roughness: 0.52,
    sheen: 0.35,
    sheenRoughness: 0.6,
    sheenColor: new Color('#ffd2c4'),
    specularIntensity: 0.55,
    clearcoat: 0.04,
    clearcoatRoughness: 0.5,
  });
  const uniforms = {
    skinScatterColor: { value: new Color(1.0, 0.36, 0.24) },
    skinWrap: { value: 0.55 },
    skinTransmission: { value: 0.35 },
  };
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.fragmentShader = shader.fragmentShader.replace(
      '#include <lights_physical_pars_fragment>',
      `#include <lights_physical_pars_fragment>
uniform vec3 skinScatterColor;
uniform float skinWrap;
uniform float skinTransmission;

void RE_Direct_Skin( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal,
    const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material,
    inout ReflectedLight reflectedLight ) {
  RE_Direct_Physical( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
  float ndl = dot( geometryNormal, directLight.direction );
  float wrapped = max( ( ndl + skinWrap ) / ( 1.0 + skinWrap ), 0.0 );
  float terminator = max( wrapped - max( ndl, 0.0 ), 0.0 );
  vec3 backDir = normalize( directLight.direction + geometryNormal * 0.4 );
  float transmitted = pow( saturate( dot( geometryViewDir, -backDir ) ), 4.0 ) * skinTransmission;
  reflectedLight.directDiffuse += directLight.color * BRDF_Lambert( material.diffuseColor ) * skinScatterColor * ( terminator + transmitted );
}
#undef RE_Direct
#define RE_Direct RE_Direct_Skin`,
    );
  };
  // 注入代码不随实例变化，给一个固定的缓存键即可复用同一程序
  material.customProgramCacheKey = () => 'skin-sss';
  return material;
}

/**
 * 布料表面的质感（物理材质的参数），区分不同面料：
 *   - 绒面光泽（sheen）：掠射角处泛起的柔和亮边，呢料、绒面强，平纹棉布弱，尼龙几乎没有；
 *   - 粗糙度与镜面反射：棉布哑光，尼龙有一层亮光；
 *   - 清漆层（clearcoat）：羽绒服面料的涂层光泽，鼓包的顶上一道高光。
 */
export interface FabricFinish {
  /** 写实模式的染色，与布料顶点色相乘。 */
  color?: string;
  roughness: number;
  sheen: number;
  sheenRoughness: number;
  specularIntensity: number;
  clearcoat: number;
  clearcoatRoughness: number;
}

/** 布料材质，颜色取顶点色（衣服、人台各自的颜色）；质感由 finishFabric 设置 */
export function createFabricMaterial(finish: FabricFinish): MeshPhysicalMaterial {
  return new MeshPhysicalMaterial({ vertexColors: true, sheenColor: new Color('#ffffff'), ...finish });
}

/** 缝线凹痕的深浅（凹凸贴图的强度） */
const SEAM_BUMP = 1.5;

/** 换一种面料的质感；seams 为衣服的缝线贴图（灰度，越暗越凹），既压暗颜色也作凹凸 */
export function finishFabric(material: MeshPhysicalMaterial, finish: FabricFinish, seams: Texture): void {
  if (material.map !== seams) material.needsUpdate = true;
  material.setValues({ color: 0xffffff, ...finish, map: seams, bumpMap: seams, bumpScale: SEAM_BUMP });
}

/** 明暗分区：按光照强度量化成 2 或 3 个色阶，作线稿下叠加的明暗 */
export function createToonMaterial(steps: 2 | 3): MeshToonMaterial {
  const levels = steps === 2 ? [70, 255] : [55, 150, 255];
  const gradient = new DataTexture(Uint8Array.from(levels), levels.length, 1, RedFormat);
  gradient.minFilter = NearestFilter;
  gradient.magFilter = NearestFilter;
  gradient.needsUpdate = true;
  return new MeshToonMaterial({ color: '#e7e2d8', gradientMap: gradient });
}

/**
 * 二分阴影：只分受光与背光两个色块（素描里的「黑白二分」），用于看清明暗交界线与投影的形状。
 * 只看主光：受光强度（表面法线与主光方向夹角的余弦）不低于 threshold 且不在投影里为亮面，其余为暗面；
 * 阈值为 0 时只有背光处是暗面，越大暗面越多，受光面里的起伏（衣褶、骨点）也分出明暗。
 * 环境光与轮廓光不参与，暗面是一整块平色。
 * 主光总是第一个方向光（three.js 把投射阴影的光排在前面，不投射时按加入顺序，见 Lighting）。
 */
export function createNotanMaterial(threshold: IUniform<number>): MeshLambertMaterial {
  const material = new MeshLambertMaterial();
  const uniforms = {
    notanLight: { value: new Color('#ece7de') },
    notanShadow: { value: new Color('#6f6964') },
    notanThreshold: threshold,
  };
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.fragmentShader = shader.fragmentShader
      .replace('void main() {', 'uniform vec3 notanLight;\nuniform vec3 notanShadow;\nuniform float notanThreshold;\nvoid main() {')
      .replace(
        '#include <opaque_fragment>',
        `float keyLit = 0.0;
#if NUM_DIR_LIGHTS > 0
  keyLit = step( notanThreshold, dot( normal, directionalLights[ 0 ].direction ) );
  #if defined( USE_SHADOWMAP ) && NUM_DIR_LIGHT_SHADOWS > 0
    DirectionalLightShadow keyShadow = directionalLightShadows[ 0 ];
    keyLit *= step( 0.5, getShadow( directionalShadowMap[ 0 ], keyShadow.shadowMapSize, keyShadow.shadowIntensity, keyShadow.shadowBias, keyShadow.shadowRadius, vDirectionalShadowCoord[ 0 ] ) );
  #endif
#endif
gl_FragColor = vec4( mix( notanShadow, notanLight, keyLit ), 1.0 );`,
      );
  };
  material.customProgramCacheKey = () => 'notan';
  return material;
}
