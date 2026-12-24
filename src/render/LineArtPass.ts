import {
  Color,
  DepthTexture,
  DoubleSide,
  MeshNormalMaterial,
  ShaderMaterial,
  Vector2,
  WebGLRenderTarget,
  type Camera,
  type PerspectiveCamera,
  type Scene,
  type WebGLRenderer,
} from 'three';
import { FullScreenQuad } from 'three/addons/postprocessing/Pass.js';
import { FABRIC_ID } from '../garment/clothProtocol';
import { RIDGE_FIELD, RIDGE_LINE } from './apparentRidges';

export interface LineArtOptions {
  /** 只在衣物线稿中计算脊线 */
  fabric: boolean;
  /** 线宽（像素，CSS 像素） */
  width: number;
  /** 自然褶皱开始显线的夹角（度） */
  threshold: number;
  /** 线下叠加明暗分区 */
  shade: boolean;
}

/**
 * 屏幕空间线稿：
 *   1. 用法线材质渲染一遍，得到视空间法线（RGB）+ 覆盖遮罩与部件编号（A）+ 深度；
 *   2. 衣物按可见法线计算视角相关的曲率；需要阴影时另画明暗底色；
 *   3. 全屏合成：遮罩边界 = 外轮廓；深度跳变 = 遮挡线；曲率峰值 = 自然褶皱；
 *      编号跳变 = 熨线与部件交界，叠层贴合时仍然可见。
 * 合成时同时写回深度，让之后绘制的网格、骨骼等叠加物仍能被手正确遮挡。
 */
export class LineArtPass {
  private readonly normalTarget: WebGLRenderTarget;
  private readonly ridgeTarget = new WebGLRenderTarget(1, 1, { depthBuffer: false });
  private readonly ridgeQuad: FullScreenQuad;
  private readonly ridgeStep = { value: new Vector2() };
  private readonly shadeTarget = new WebGLRenderTarget(1, 1);
  /** 双面：开口的衣服从领口、袖口能看到里面 */
  private readonly normalMaterial = createNormalMaterial();
  private readonly quad: FullScreenQuad;
  private readonly material: ShaderMaterial;
  private readonly size = new Vector2();
  private readonly clearColor = new Color();

  constructor() {
    this.normalTarget = new WebGLRenderTarget(1, 1, { depthTexture: new DepthTexture(1, 1) });
    const tNormal = { value: this.normalTarget.texture };
    this.ridgeQuad = new FullScreenQuad(new ShaderMaterial({
      uniforms: { tNormal, ridgeStep: this.ridgeStep },
      vertexShader: VERTEX,
      fragmentShader: SURFACE + RIDGE_FIELD,
      depthTest: false,
      depthWrite: false,
    }));
    this.material = new ShaderMaterial({
      uniforms: {
        tNormal,
        tRidge: { value: this.ridgeTarget.texture },
        ridgeStep: this.ridgeStep,
        tDepth: { value: this.normalTarget.depthTexture },
        tShade: { value: this.shadeTarget.texture },
        lineWidth: { value: 1.5 },
        creaseRange: { value: new Vector2() },
        pixelScale: { value: 0 },
        useShade: { value: false },
        paper: { value: new Color('#f4f1ea') },
        ink: { value: new Color('#1d1b1a') },
        cameraNear: { value: 0.01 },
        cameraFar: { value: 10 },
      },
      vertexShader: VERTEX,
      fragmentShader: SURFACE + FRAGMENT,
      depthTest: false,
      depthWrite: true,
    });
    this.quad = new FullScreenQuad(this.material);
  }

  render(renderer: WebGLRenderer, scene: Scene, camera: PerspectiveCamera, options: LineArtOptions): void {
    renderer.getDrawingBufferSize(this.size);
    this.normalTarget.setSize(this.size.x, this.size.y);
    if (options.shade) this.shadeTarget.setSize(this.size.x, this.size.y);

    const background = scene.background;
    const clearAlpha = renderer.getClearAlpha();
    renderer.getClearColor(this.clearColor);
    scene.background = null;
    renderer.setClearColor(0x000000, 0);

    scene.overrideMaterial = this.normalMaterial;
    this.renderTo(renderer, scene, camera, this.normalTarget);
    scene.overrideMaterial = null;
    if (options.shade) this.renderTo(renderer, scene, camera, this.shadeTarget);

    scene.background = background;
    renderer.setClearColor(this.clearColor, clearAlpha);

    if (options.fabric) {
      // 每个 CSS 像素估计一次曲率，在输出分辨率上定位峰顶和描边。
      const dpr = renderer.getPixelRatio();
      this.ridgeStep.value.set(2 * dpr / this.size.x, 2 * dpr / this.size.y);
      this.ridgeTarget.setSize(Math.round(this.size.x / dpr), Math.round(this.size.y / dpr));
      renderer.setRenderTarget(this.ridgeTarget);
      this.ridgeQuad.render(renderer);
    }

    const u = this.material.uniforms;
    u.lineWidth.value = options.width * renderer.getPixelRatio();
    // 固定 10° 从浅线渐变到实线，低阈值时也能保留曲面的层次。
    const angle = options.threshold * Math.PI / 180;
    u.creaseRange.value.set(2 - 2 * Math.cos(angle), 2 - 2 * Math.cos(angle + 10 * Math.PI / 180));
    // 深度为 1 时，一个缓冲区像素在相机空间里的边长。
    u.pixelScale.value = 2 / (camera.projectionMatrix.elements[5] * this.size.y);
    u.useShade.value = options.shade;
    u.cameraNear.value = camera.near;
    u.cameraFar.value = camera.far;
    renderer.setRenderTarget(null);
    renderer.clear();
    this.quad.render(renderer);
  }

  private renderTo(renderer: WebGLRenderer, scene: Scene, camera: Camera, target: WebGLRenderTarget): void {
    renderer.setRenderTarget(target);
    renderer.clear();
    renderer.render(scene, camera);
  }
}

/** 几何体上记录部件编号（0 起的小整数）的顶点属性；没有这一属性的都是 0。编号突变处画线，同一部件里可以缓缓变化 */
export const PART_ATTRIBUTE = 'part';
/** RGBA8 的 A 通道每个编号占 4 级，保留半级折线标记。0 留给背景，支持 64 个编号。 */
const PART_STEP = 4 / 255;

/** 视空间法线写入 RGB，部件编号写入 A */
function createNormalMaterial(): MeshNormalMaterial {
  const material = new MeshNormalMaterial({ side: DoubleSide });
  const atEnd = /}\s*$/;
  material.onBeforeCompile = (shader) => {
    shader.vertexShader = `attribute float ${PART_ATTRIBUTE};\nvarying float vPart;\n${shader.vertexShader.replace(atEnd, `vPart = ${PART_ATTRIBUTE};\n}`)}`;
    shader.fragmentShader = `varying float vPart;\n${shader.fragmentShader.replace(atEnd, `gl_FragColor.a = 1.0 - ${PART_STEP} * vPart;\n}`)}`;
  };
  return material;
}

const VERTEX = /* glsl */ `
  varying vec2 vUv;
  void main() { vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }
`;

const SURFACE = /* glsl */ `
  bool isFabric(float id) { return id > 0.0 && id < ${1 - PART_STEP * (FABRIC_ID - 0.5)}; }
  // 离散编号相差至少 3 级才出线，忽略单侧的半级渐变（2 级）。
  bool sameSurface(float a, float b) { return abs(a - b) < ${PART_STEP * 0.625}; }
`;

const FRAGMENT = /* glsl */ `
  #include <packing>
  uniform sampler2D tNormal;
  uniform sampler2D tDepth;
  uniform sampler2D tShade;
  uniform float lineWidth;
  uniform vec2 creaseRange;
  uniform float pixelScale;
  uniform bool useShade;
  uniform vec3 paper;
  uniform vec3 ink;
  uniform float cameraNear;
  uniform float cameraFar;
  varying vec2 vUv;

  ${RIDGE_LINE}

  // 用深度纹理实际采样的像素中心还原相机空间位置。
  vec3 viewPoint(ivec2 pixel) {
    float d = texelFetch(tDepth, pixel, 0).x;
    vec2 offset = vec2(pixel) + 0.5 - 0.5 * vec2(textureSize(tDepth, 0));
    return vec3(offset * pixelScale, -1.0) * -perspectiveDepthToViewZ(d, cameraNear, cameraFar);
  }

  float innerLine(ivec2 pixel, vec4 center, vec3 p) {
    vec4 s = texelFetch(tNormal, pixel, 0);
    if (s.a == 0.0) return 0.0;
    if (!sameSurface(s.a, center.a)) return 1.0;

    // 遮挡只画在后侧。以像素为单位量邻点高出切平面多少，排除斜面自身的深度变化。
    vec3 delta = viewPoint(pixel) - p;
    float gap = dot(center.rgb * 2.0 - 1.0, delta) / (-p.z * pixelScale);
    float occlusion = delta.z > 0.0 ? smoothstep(1.0, 2.5, gap) : 0.0;
    if (isFabric(center.a)) return occlusion;
    // 手和人台保留原来的法线差检测。
    vec3 dn = (s.rgb - center.rgb) * 2.0;
    return max(occlusion, smoothstep(creaseRange.x, creaseRange.y, dot(dn, dn)));
  }

  void main() {
    ivec2 here = ivec2(gl_FragCoord.xy);
    ivec2 last = textureSize(tNormal, 0) - 1;
    vec4 center = texelFetch(tNormal, here, 0);
    bool covered = center.a > 0.0;
    vec3 p = viewPoint(here);
    // 编号不能插值。分别检测相邻的整数半径，再按小数部分混合线条的覆盖率。
    vec2 radii = lineWidth * vec2(0.5, 0.35);
    float line = isFabric(center.a) ? ridgeLine(vUv, radii.y) : 0.0;
    const ivec2 dirs[8] = ivec2[8](
      ivec2(1,0), ivec2(-1,0), ivec2(0,1), ivec2(0,-1),
      ivec2(1,1), ivec2(-1,1), ivec2(1,-1), ivec2(-1,-1)
    );
    for (int i = 0; i < 8; i++) {
      vec2 steps = radii * (i < 4 ? 1.0 : 0.70710678);
      for (int j = 0; j < 2; j++) {
        ivec2 distance = ivec2(floor(steps)) + j;
        vec2 weight = j == 0 ? vec2(1.0) : fract(steps);
        if (distance.x > 0 && weight.x > line) {
          ivec2 rim = clamp(here + dirs[i] * distance.x, ivec2(0), last);
          if (covered != (texelFetch(tNormal, rim, 0).a > 0.0)) line = weight.x;
        }
        if (covered && distance.y > 0 && weight.y > line) {
          ivec2 pixel = clamp(here + dirs[i] * distance.y, ivec2(0), last);
          line = max(line, weight.y * innerLine(pixel, center, p));
        }
      }
    }

    vec3 base = paper;
    if (useShade && covered) base = mix(paper, texture2D(tShade, vUv).rgb, 0.85);
    gl_FragColor = vec4(mix(base, ink, line), 1.0);
    #include <colorspace_fragment>
    gl_FragDepth = covered ? texture2D(tDepth, vUv).x : 1.0;
  }
`;
