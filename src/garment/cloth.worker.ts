/// <reference lib="webworker" />
import { Vector3 } from 'three';
import { createFrames, type TorsoFrames } from '../torso/skeleton';
import { INFLUENCES } from '../torso/skinning';
import { ClothGpu, GpuOpenError } from './clothGpu';
import { FABRIC_ID, readPose, type ClothFailure, type ClothRequest, type ClothResponse, type DressOptions, type DressedFrame, type DressedGarment, type GarmentPart, type Restore } from './clothProtocol';
import { ClothSimulation } from './ClothSimulation';
import type { Standing } from './ClothSolver';
import type { Cut } from './cut';
import { garmentSpec, remeshed, sizedGarment, tunedFabric, type GarmentSpec } from './garments';
import { buildGarment, type GarmentMesh } from './pattern';
import { bakedPose, bakedStanding, preloadPoses } from './baked';

/**
 * 布料模拟的 Worker：生成版型网格（几百毫秒）与每帧的模拟（显卡计算，前后的准备在这里）都不占主线程。
 * 主线程（ClothClient）发来穿哪件衣服、每帧人台的姿态，这里回传衣服的形状连同它对应的姿态：
 * 结果比画面晚几帧、动作快时还会落后更多，主线程按两个姿态之差把衣服带到当前的姿态（DressedForm）。
 */

interface Pattern {
  /** 裁片时的裙长、袖长、精度 */
  cut: string;
  mesh: GarmentMesh;
  /** 最近一次站好的布形，key 为当时的面料与解开的扣子 */
  worn?: { key: string; standing: Standing };
}

/** 版型网格按规格缓存：换回穿过的衣服、版型不必重新生成，面料、扣子没变时也不必重新站好 */
const patterns = new Map<GarmentSpec, Pattern>();
const gravity = new Vector3(0, -9.8, 0);
let simulation: { id: number; options: DressOptions; spec: GarmentSpec; cloth: ClothSimulation; restart: (seat?: TorsoFrames) => void } | null = null;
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

/** 要还原的布形，预先算好的现去取。没有时为 undefined */
const shapeOf = async (options: DressOptions, restore?: Restore) => restore && 'preset' in restore ? bakedPose(options, restore) : restore;

async function restoreTo(cloth: ClothSimulation, shape: Awaited<ReturnType<typeof shapeOf>>): Promise<boolean> {
  return !!shape && cloth.restore({ pattern: cloth.pattern, ...shape }, !('settled' in shape) || shape.settled);
}

/** 每片裁片各是一个线稿分区，缝线两侧编号不同，中间就有线 */
function panelIds({ index, vertex }: Cut, panel: Uint8Array): Float32Array {
  const ids = new Float32Array(vertex.length);
  const corners = index.length / panel.length;
  index.forEach((v, corner) => { ids[v] = FABRIC_ID + panel[Math.floor(corner / corners)]; });
  return ids;
}

/** 穿着期间不变的数据：布料曲面展开到裁片顶点，后面接上前片交叠的边、皮带 */
function garmentOf({ sheet, collar, buttons, fasteners, belt, panel, sash, seamLines }: GarmentMesh, { surface, body, source, lap, holes, collar: leaf }: ClothSimulation): DressedGarment {
  const { cut, skin } = surface;
  const { index, uv, vertex } = cut;
  const trim = lap ?? holes;
  const facing = leaf?.trim;
  const cloth = [...(holes?.index ?? index), ...(lap?.index ?? []).map((v) => v + vertex.length)];
  if (facing) for (const v of facing.index) cloth.push(source.length + v);
  const beltStart = source.length + (facing ? facing.positions.length / 3 : 0);
  // 细分把每个三角形原位分成同样多个，布腰带的几片排在衣身之后，按比例就是它开始的地方
  const sashStart = sash === undefined ? cloth.length : panel.indexOf(sash) * (index.length / panel.length);
  const fabric: GarmentPart[] = [{ material: 'cloth', start: 0, count: sashStart }];
  if (sash !== undefined) fabric.push({ material: 'sash', start: sashStart, count: cloth.length - sashStart });
  return {
    room: body.room,
    index: Uint32Array.from([...cloth, ...(belt?.index ?? []).map((v) => v + beltStart)]),
    parts: [...fabric, ...(belt?.parts ?? []).map((part) => ({ ...part, start: part.start + cloth.length }))],
    uv: Float32Array.from([...uv, ...(trim?.uv ?? []), ...(facing?.uv ?? []), ...(belt?.uv ?? [])]),
    joints: Uint16Array.from(gather(skin.joints, INFLUENCES, source, facing?.joints, belt?.joints)),
    weights: gather(skin.weights, INFLUENCES, source, facing?.weights, belt?.weights),
    lineIds: lap ? lap.raised.map((lift) => FABRIC_ID + lift) : seamLines ? panelIds(cut, panel) : surface.foldIds(FABRIC_ID + 1),
    sheet,
    trims: { collar: facing ? null : collar, buttons, anchors: Uint32Array.from(fasteners, (f) => vertex.indexOf(f.button)) },
  };
}

/** 正在处理、上一条处理完的消息，随设备丢失一起上报。有的系统会中止一次占用显卡太久的网页 */
let running: { type: ClothRequest['type']; since: number } | null = null;
let finished = 'none';

const elapsed = ({ type, since }: NonNullable<typeof running>) => `${type} ${Math.round(performance.now() - since)} ms`;

/** 打开显卡设备。驱动重启、系统休眠时设备会丢失，显存里的衣服也没了：通知主线程重新穿上 */
async function openGpu(): Promise<ClothGpu> {
  const opened = await ClothGpu.open(navigator.gpu);
  gpu = opened;
  void opened.device.lost.then(({ reason, message }) => {
    if (gpu !== opened) return;
    gpu = simulation = null;
    post({ type: 'lost', detail: `${reason} ${message}; running: ${running ? elapsed(running) : 'none'}; finished: ${finished}` });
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
    // 只保留最近一次裁好的裙长、袖长、精度，拖动滑杆不会积累几十份网格。
    const { pleatedLength, sleeve, detail } = data;
    const cut = JSON.stringify([pleatedLength, sleeve, detail]);
    const cached = patterns.get(spec);
    const last = cached?.cut === cut ? cached : undefined;
    const key = JSON.stringify([data.tuning, data.unbuttoned]);
    // 裁片会占住线程几百毫秒，布形的文件在它之前就开始取。
    const baking = Promise.all([bakedStanding(data), shapeOf(data, data.restore)]);
    const pattern: Pattern = last ?? { cut, mesh: buildGarment(remeshed(sizedGarment(spec, pleatedLength, sleeve), detail)) };
    patterns.set(spec, pattern);
    const { mesh } = pattern;
    const [standing, shape] = await baking;
    const worn = last?.worn?.key === key ? last.worn.standing : standing;
    simulation?.cloth.dispose();
    const cloth = new ClothSimulation(opened, mesh, tunedFabric(spec, data.tuning), data.unbuttoned);
    // 首批物理计算提交后，利用等 GPU 回读的时间整理只依赖版型的显示数据。
    const [restart, garment] = await Promise.all([
      cloth.prepareStanding(gravity, worn),
      Promise.resolve().then(() => garmentOf(mesh, cloth)),
    ]);
    if (gpu !== opened) return;
    pattern.worn = { key, standing: cloth.standing };
    simulation = { id: data.id, options: data, spec, cloth, restart };
    const { frame, transfer } = frameOf(cloth);
    const restored = await restoreTo(cloth, shape) ? frameOf(cloth) : undefined;
    if (restored) transfer.push(...restored.transfer);
    // 仅移交刚生成的数组。裁片和配件还会在下次穿衣时复用。
    transfer.push(garment.index.buffer, garment.uv.buffer, garment.joints.buffer, garment.weights.buffer, garment.lineIds.buffer);
    post({ type: 'dressed', id: data.id, garment, frame, restored: restored?.frame }, transfer);
    preloadPoses(data);
    return;
  }
  if (data.type === 'tune') {
    if (simulation?.id !== data.id) return;
    const { tuning } = data;
    simulation.options = { ...simulation.options, tuning };
    simulation.cloth.tune(tunedFabric(simulation.spec, tuning));
    return;
  }
  if (data.type === 'restore') {
    const worn = simulation?.id === data.id ? simulation : null;
    const { frame, transfer } = worn && await restoreTo(worn.cloth, await shapeOf(worn.options, data.restore)) ? frameOf(worn.cloth) : { frame: null, transfer: [] };
    post({ type: 'restored', id: data.id, frame }, transfer);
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
  // 拖动和重铺的结果立即显示，其余的连续提交，显示晚一帧
  const immediate = data.grab || (data.restart && data.restart !== 'standing');
  const changed = immediate ? await cloth.step(gravity, data.dt, data.wind, data.grab) : await cloth.stream(gravity, data.dt, data.wind);
  if (!changed) {
    post({ type: 'stepped', id: data.id, frame: null });
    return;
  }
  const { frame, transfer } = frameOf(cloth);
  post({ type: 'stepped', id: data.id, frame }, transfer);
}

// 依次处理：一帧还在显卡上计算时，换衣服的消息排在后面
let queue = Promise.resolve();
self.onmessage = ({ data }: MessageEvent<ClothRequest>) => {
  queue = queue.then(async () => {
    running = { type: data.type, since: performance.now() };
    await handle(data);
    finished = elapsed(running);
    running = null;
  }).catch((error: unknown) => {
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
