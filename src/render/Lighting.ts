import {
  DirectionalLight,
  HemisphereLight,
  MathUtils,
  PMREMGenerator,
  Vector3,
  type Camera,
  type Scene,
  type WebGLRenderer,
} from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import type { LightState } from '../state';

/**
 * 主光方位角、高度角（度）→ 指向光源的单位向量，坐标为（右、上、朝镜头）：方位 0 为正对镜头方向打光，
 * 正值来自右侧；高度正值来自上方。光照与光照盒子控件共用
 */
export function lightDirection(azimuth: number, elevation: number, out: Vector3): Vector3 {
  const az = MathUtils.degToRad(azimuth);
  const el = MathUtils.degToRad(elevation);
  return out.set(Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el));
}

/** 方位角归到 (-180, 180] */
export const wrapAzimuth = (degrees: number) => 180 - ((((180 - degrees) % 360) + 360) % 360);

/** lightDirection 的逆：指向光源的方向 → 方位角（归到 (-180, 180]）、高度角（度，取整） */
export function lightAngles(direction: Vector3): { azimuth: number; elevation: number } {
  const d = v0.copy(direction).normalize();
  return {
    azimuth: wrapAzimuth(Math.round(MathUtils.radToDeg(Math.atan2(d.x, d.z)))),
    elevation: Math.round(MathUtils.radToDeg(Math.asin(MathUtils.clamp(d.y, -1, 1)))),
  };
}

const v0 = new Vector3();

/** 阴影相机覆盖范围（米），够容纳双手 */
const SHADOW_EXTENT = 0.32;
const LIGHT_DISTANCE = 1;

/**
 * 三点布光：主光（投射阴影）+ 轮廓光（从主光对侧后方勾边）+ 环境光（半球光 + 室内环境贴图）。
 * 主光方向用相对镜头的方位角/高度角描述：画面上「左上方打光」转到哪个视角都是左上方。
 */
export class Lighting {
  private readonly key = new DirectionalLight('#fff6ec', 1);
  private readonly rim = new DirectionalLight('#dfe8ff', 1);
  private readonly hemi = new HemisphereLight('#f2f4ff', '#3a3430', 1);
  private state!: LightState;

  private readonly right = new Vector3();
  private readonly up = new Vector3();
  private readonly back = new Vector3();
  private readonly dir = new Vector3();

  constructor(private readonly scene: Scene, renderer: WebGLRenderer) {
    const pmrem = new PMREMGenerator(renderer);
    scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    pmrem.dispose();

    const shadow = this.key.shadow;
    shadow.mapSize.set(2048, 2048);
    Object.assign(shadow.camera, {
      left: -SHADOW_EXTENT,
      right: SHADOW_EXTENT,
      top: SHADOW_EXTENT,
      bottom: -SHADOW_EXTENT,
      near: 0.05,
      far: LIGHT_DISTANCE * 2,
    });
    shadow.camera.updateProjectionMatrix();
    this.key.castShadow = true;
    // 蒙皮网格自阴影：用法线偏移消除条纹，同时保留手指间的接触阴影
    shadow.bias = -0.0002;
    shadow.normalBias = 0.0015;
    shadow.radius = 3;

    scene.add(this.key, this.key.target, this.rim, this.rim.target, this.hemi);
  }

  apply(state: LightState): void {
    this.state = state;
    this.key.intensity = state.intensity;
    this.rim.intensity = state.rim * 2.5;
    this.rim.visible = state.rim > 0;
    this.hemi.intensity = state.ambient * 0.8;
    this.scene.environmentIntensity = state.ambient * 0.7;
  }

  /** 每帧根据镜头与主体位置摆放光源 */
  update(camera: Camera, target: Vector3): void {
    const { azimuth, elevation } = this.state;
    // 镜头这一帧刚动过，矩阵要到渲染时才更新。不先算好，灯光会按旧的朝向闪一帧
    camera.updateMatrixWorld();
    camera.matrixWorld.extractBasis(this.right, this.up, this.back);

    const key = lightDirection(azimuth, elevation, v0);
    this.direction(key.x, key.y, key.z);
    this.place(this.key, target);

    // 轮廓光：主光的水平对侧、从主体后方略高处照来
    this.direction(-Math.sin(MathUtils.degToRad(azimuth)) * 0.6, 0.35, -0.75);
    this.place(this.rim, target);
  }

  private direction(x: number, y: number, z: number): void {
    this.dir.set(0, 0, 0).addScaledVector(this.right, x).addScaledVector(this.up, y).addScaledVector(this.back, z).normalize();
  }

  private place(light: DirectionalLight, target: Vector3): void {
    light.position.copy(target).addScaledVector(this.dir, LIGHT_DISTANCE);
    light.target.position.copy(target);
    light.target.updateMatrixWorld();
  }
}
