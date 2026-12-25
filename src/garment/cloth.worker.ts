/// <reference lib="webworker" />
import { Vector3 } from 'three';
import { createFrames, type TorsoFrames } from '../torso/skeleton';
import { INFLUENCES } from '../torso/skinning';
import { ClothGpu, GpuOpenError } from './clothGpu';
import { FABRIC_ID, readPose, type ClothFailure, type ClothRequest, type ClothResponse, type DressedFrame, type DressedGarment } from './clothProtocol';
import { ClothSimulation } from './ClothSimulation';
import { garmentSpec, sizedGarment, tunedFabric, type GarmentSpec } from './garments';
import { buildGarment, type GarmentMesh } from './pattern';

/**
 * 布料模拟的 Worker：生成版型网格（几百毫秒）与每帧的模拟（显卡计算，前后的准备在这里）都不占主线程。
 * 主线程（ClothClient）发来穿哪件衣服、每帧人台的姿态，这里回传衣服的形状连同它对应的姿态：
 * 结果比画面晚几帧、动作快时还会落后更多，主线程按两个姿态之差把衣服带到当前的姿态（DressedForm）。
 */

/** 版型网格按规格缓存：换回穿过的衣服、版型不必重新生成 */
const patterns = new Map<GarmentSpec, { length: number | null; sleeve: number; mesh: GarmentMesh }>();
const gravity = new Vector3(0, -9.8, 0);
let simulation: { id: number; cloth: ClothSimulation; restart: (seat?: TorsoFrames) => void } | null = null;
/** 第一次穿衣服时打开；设备丢失后重新打开 */
let gpu: ClothGpu | null = null;

const post = (message: ClothResponse, transfer: Transferable[] = []) => self.postMessage(message, transfer);

/** 衣服当前的形状（展开到裁片顶点，转交给主线程）与它对应的姿态 */
function frameOf(cloth: ClothSimulation): { frame: DressedFrame; transfer: Transferable[] } {
  const { surface, belt, lap, holes, collar } = cloth;
  const { pattern, particles, pose } = cloth.snapshot();
  const { vertex } = surface.cut;
  const trim = lap ?? holes;
  const frame = {
    positions: gather(surface.positions, 3, vertex, trim?.positions, collar?.positions, belt?.positions),
    normals: gather(surface.normals, 3, surface.normalOf, trim?.normals, collar?.normals, belt?.normals),
    pattern, particles, pose,
  };
  holes?.placeButtons(frame.positions, frame.normals);
  lap?.raise(frame.positions, frame.normals, vertex.length);
  return { frame, transfer: [particles.buffer, frame.positions.buffer, frame.normals.buffer, pose.q.buffer, pose.p.buffer] };
}

/** 按下标取出每顶点 size 个的数据，后面接上各个 tails（前片的边、皮带的顶点） */
function gather(values: ArrayLike<number>, size: number, indices: Uint32Array, ...tails: (ArrayLike<number> | undefined)[]): Float32Array<ArrayBuffer> {
  const rest = tails.filter((tail) => tail !== undefined);
  const out = new Float32Array(rest.reduce((sum, tail) => sum + tail.length, indices.length * size));
  for (let i = 0; i < indices.length; i++) for (let k = 0; k < size; k++) out[i * size + k] = values[indices[i] * size + k];
  let end = indices.length * size;
  for (const tail of rest) {
    out.set(tail, end);
    end += tail.length;
  }
  return out;
}

/** 穿着期间不变的数据：布料曲面展开到裁片顶点，后面接上前片交叠的边、皮带 */
function garmentOf({ sheet, collar, buttons, fasteners, belt }: GarmentMesh, { surface, body, source, lap, holes, collar: leaf }: ClothSimulation): DressedGarment {
  const { cut, skin } = surface;
  const { index, uv, vertex } = cut;
  const trim = lap ?? holes;
  const facing = leaf?.trim;
  const cloth = [...(holes?.index ?? index), ...(lap?.index ?? []).map((v) => v + vertex.length)];
  if (facing) for (const v of facing.index) cloth.push(source.length + v);
  const beltStart = source.length + (facing ? facing.positions.length / 3 : 0);
  return {
    crevice: body.crevice,
    index: Uint32Array.from([...cloth, ...(belt?.index ?? []).map((v) => v + beltStart)]),
    parts: [{ material: 'cloth', start: 0, count: cloth.length }, ...(belt?.parts ?? []).map((part) => ({ ...part, start: part.start + cloth.length }))],
    uv: Float32Array.from([...uv, ...(trim?.uv ?? []), ...(facing?.uv ?? []), ...(belt?.uv ?? [])]),
    joints: Uint16Array.from(gather(skin.joints, INFLUENCES, source, facing?.joints, belt?.joints)),
    weights: gather(skin.weights, INFLUENCES, source, facing?.weights, belt?.weights),
    lineIds: lap ? lap.raised.map((lift) => FABRIC_ID + lift) : surface.foldIds(FABRIC_ID + 1),
    sheet,
    trims: { collar: facing ? null : collar, buttons, anchors: Uint32Array.from(fasteners, (f) => vertex.indexOf(f.button)) },
  };
}

/** 打开显卡设备。驱动重启、系统休眠时设备会丢失，显存里的衣服也没了：通知主线程重新穿上 */
async function openGpu(): Promise<ClothGpu> {
  const opened = await ClothGpu.open(navigator.gpu);
  gpu = opened;
  void opened.device.lost.then(() => {
    if (gpu !== opened) return;
    gpu = simulation = null;
    post({ type: 'lost' });
  });
  return opened;
}

async function handle(data: ClothRequest): Promise<void> {
  if (data.type === 'dress') {
    if (!navigator.gpu) {
      const reason = self.isSecureContext ? 'unsupported' : 'insecure';
      post({ type: 'unavailable', id: data.id, failure: { reason, detail: 'WorkerNavigator.gpu missing' } });
      return;
    }
    // 消息串行处理，只缓存已成功打开的设备，失败后下一次穿衣重新申请。
    const opened = gpu ?? await openGpu();
    const spec = garmentSpec(data.kind, data.fit, data.upperFigure);
    // 只保留最近一次裁好的裙长、袖长，拖动滑杆不会积累几十份网格。
    let pattern = patterns.get(spec);
    if (!pattern || pattern.length !== data.pleatedLength || pattern.sleeve !== data.sleeve) {
      const { pleatedLength: length, sleeve } = data;
      pattern = { length, sleeve, mesh: buildGarment(sizedGarment(spec, length, sleeve)) };
      patterns.set(spec, pattern);
    }
    const { mesh } = pattern;
    simulation?.cloth.dispose();
    const cloth = new ClothSimulation(opened, mesh, tunedFabric(spec, data.tuning), data.unbuttoned);
    // 首批物理计算提交后，利用等 GPU 回读的时间整理只依赖版型的显示数据。
    const [restart, garment] = await Promise.all([
      cloth.prepareStanding(gravity),
      Promise.resolve().then(() => garmentOf(mesh, cloth)),
    ]);
    if (gpu !== opened) return;
    simulation = { id: data.id, cloth, restart };
    const { frame, transfer } = frameOf(cloth);
    const restored = data.restore && cloth.restore(data.restore) ? frameOf(cloth) : undefined;
    if (restored) transfer.push(...restored.transfer);
    // 仅移交刚生成的数组。裁片和配件还会在下次穿衣时复用。
    transfer.push(garment.index.buffer, garment.uv.buffer, garment.joints.buffer, garment.weights.buffer, garment.lineIds.buffer);
    post({ type: 'dressed', id: data.id, garment, frame, restored: restored?.frame }, transfer);
    return;
  }
  // 换了衣服之后才到的上一件的帧：不模拟，只回应，主线程据此继续发下一帧
  if (!simulation || simulation.id !== data.id) {
    post({ type: 'stepped', id: data.id, frame: null });
    return;
  }
  if (data.restart === 'standing') simulation.restart();
  const { cloth } = simulation;
  const frames = createFrames(cloth.pose.figure);
  if (data.restart === 'frontSeat') simulation.restart(readPose(data.route[0], frames));
  if (data.restart === 'lift') await cloth.redrape(gravity);
  if (data.restart === 'drape') await cloth.drape(readPose(data.route[0], frames));
  for (const pose of data.route) cloth.head(readPose(pose, frames));
  if (!(await cloth.step(gravity, data.dt, data.wind, data.grab))) {
    post({ type: 'stepped', id: data.id, frame: null });
    return;
  }
  const { frame, transfer } = frameOf(cloth);
  post({ type: 'stepped', id: data.id, frame }, transfer);
}

// 依次处理：一帧还在显卡上计算时，换衣服的消息排在后面
let queue = Promise.resolve();
self.onmessage = ({ data }: MessageEvent<ClothRequest>) => {
  queue = queue.then(() => handle(data)).catch((error: unknown) => {
    // 显卡丢失会中断正在读取的帧，由 device.lost 通知主线程重新穿衣。
    if (error instanceof DOMException && error.name === 'AbortError') return;
    // 失败的请求也必须结束，不能让 rejected Promise 阻断之后的重试。
    if (gpu) {
      const { device } = gpu;
      gpu = simulation = null;
      device.destroy();
    }
    const failure: ClothFailure = error instanceof GpuOpenError
      ? { reason: error.reason, detail: error.message }
      : { reason: 'simulation', detail: String(error) };
    post({ type: 'unavailable', id: data.id, failure });
  });
};
