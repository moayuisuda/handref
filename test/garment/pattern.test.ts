import { describe, expect, it } from 'vitest';
import { Buttonholes } from '../../src/garment/Buttonholes';
import { CollarFit } from '../../src/garment/CollarFit';
import { COLLAR_AROUND, COLLAR_ROW } from '../../src/garment/trims';
import { ClothSurface } from '../../src/garment/ClothSurface';
import { BOTTOM_KINDS, DETAIL, GARMENT_KINDS, PLEATED_LENGTH, TOP_KINDS, garmentSpec, remeshed, resizePleats, type PleatedSpec, type BottomSpec, type TrousersSpec } from '../../src/garment/garments';
import { draftGarment } from '../../src/garment/draft';
import { sew, type Sewn } from '../../src/garment/panelMesh';
import { PATTERN_ANGLES, buildGarment, patternFrames } from '../../src/garment/pattern';
import { BodyShape } from '../../src/torso/bodyShape';
import { FABRIC_ID } from '../../src/garment/clothProtocol';
import { FIGURES } from '../../src/torso/figures';
import { selfCrossings } from '../selfIntersection';
import { shirts, framesOf, specOf, topSpec, meshOf, sewnTrousers } from './fixtures';
import { openings, perforatedIndex, measureEdges } from './measure';

// 缝合后两片已共用顶点，要在各自的平面裁片上量缝边。
function seamSegments({ curves, panels }: Sewn, name: string): number[][] {
  const line = curves.get(name);
  if (!line) return [];
  const lengths: number[][] = [];
  for (const { vertices, outline: { runs, points } } of panels) {
    const size = points.length / 2;
    for (const { start, segments } of runs) {
      if (segments !== line.length - 1) continue;
      const reverse: boolean = vertices[start] !== line[0];
      const at = (i: number): number => (start + (reverse ? segments - i : i)) % size;
      if (!line.every((v, i) => vertices[at(i)] === v)) continue;
      lengths.push(line.slice(1).map((_, i) => {
        const a = 2 * at(i), b = 2 * at(i + 1);
        return Math.hypot(points[a] - points[b], points[a + 1] - points[b + 1]);
      }));
    }
  }
  return lengths;
}

describe('衣服版型', () => {
  it.each(TOP_KINDS)('衬衫从下摆开襟到领口，其他款式闭合，两袖口独立，领座固定在人台上（%s）', (kind) => {
    const { positions, index, pinned, panel } = meshOf(kind);
    const { hem: hemHeight, collar: collarSpec, cell } = topSpec(kind);
    const loops = openings(index);
    const open = kind === 'shirt';
    expect(loops).toHaveLength(open ? 3 : 4);
    const height = (loop: number[]) => loop.reduce((sum, v) => sum + positions[v * 3 + 1], 0) / loop.length;
    const side = (loop: number[]) => loop.reduce((sum, v) => sum + positions[v * 3], 0) / loop.length;
    const cuffs = loops.filter((loop) => Math.abs(side(loop)) > 0.05);
    expect(cuffs).toHaveLength(2);
    const [hem, neck] = loops.filter((loop) => !cuffs.includes(loop)).sort((a, b) => height(a) - height(b));
    // 下摆和领口通过止口相连。取领座（打版的最后一片）和这条边界的交集。
    const stand = new Set(index.subarray(3 * panel.indexOf(panel[panel.length - 1])));
    const collar = open ? hem.filter((v) => stand.has(v)) : neck;
    expect(collar.length).toBeGreaterThan(10);
    // 下摆的最低点（前后中线；衬衫两侧弧形上提）
    expect(Math.min(...hem.map((v) => positions[v * 3 + 1]))).toBeCloseTo(hemHeight, 2);
    expect(height(collar)).toBeGreaterThan(1.45);
    // 两个袖口在两侧、高度相同（版型姿态左右对称）
    expect(side(cuffs[0]) * side(cuffs[1])).toBeLessThan(0);
    expect(Math.abs(height(cuffs[0]) - height(cuffs[1]))).toBeLessThan(0.01);
    // 领口一圈全部固定，其余固定点只在领座的宽度以内：袖口、下摆都是松的
    for (const v of collar) expect(pinned[v]).toBe(1);
    const band = collarSpec.stand + 2 * cell;
    const distance = (a: number, b: number) =>
      Math.hypot(positions[a * 3] - positions[b * 3], positions[a * 3 + 1] - positions[b * 3 + 1], positions[a * 3 + 2] - positions[b * 3 + 2]);
    for (let v = 0; v < pinned.length; v++) if (pinned[v]) expect(Math.min(...collar.map((e) => distance(v, e)))).toBeLessThan(band);
  });


  it.each(shirts)('翻领两端缝到纸样开口，领座不穿过领片（%s %s）', (figure, fit) => {
    const mesh = buildGarment(garmentSpec('shirt', fit, figure));
    const { collar, standTop, positions, cell } = mesh;
    const leaf = new CollarFit(collar!, standTop, positions, cell);
    const sewn = leaf.sew(mesh, new BodyShape(mesh.figure).setPose(framesOf(PATTERN_ANGLES, mesh.figure)));
    expect(selfCrossings(sewn.positions, sewn.index)).toHaveLength(0);
    // 以领面原始内外层的中点为基准，避免因网格取整把缝线向两侧缩短一格。
    const count = (COLLAR_AROUND + 1) * COLLAR_ROW;
    const root = (v: number) => (collar!.positions[3 * v] + collar!.positions[3 * (v + count)]) / 2;
    const { grid, rows } = leaf;
    const left = positions[3 * grid[0]], right = positions[3 * grid[grid.length - rows]];
    expect(Math.abs(left - root(0))).toBeLessThan(0.001);
    expect(Math.abs(right - root(COLLAR_AROUND * COLLAR_ROW))).toBeLessThan(0.001);
  });

  it.each(shirts)('每颗衬衫纽扣只穿过外襟的一个独立开口，里襟保持完整（%s %s）', (figure, fit) => {
    const spec = garmentSpec('shirt', fit, figure);
    const mesh = buildGarment(spec);
    const surface = new ClothSurface(mesh, spec.fabric.thickness);
    const holes = new Buttonholes(mesh, surface, new Set());
    const base = surface.positions.length / 3;
    const index = perforatedIndex(surface, holes);
    const loops = openings(index);
    const slots = loops.filter((loop) => loop.every((v) => v >= base));
    expect(loops).toHaveLength(3 + mesh.fasteners.length);
    expect(slots).toHaveLength(mesh.fasteners.length);
    const used = new Set(index);
    for (const { center, button } of mesh.fasteners) {
      expect(used.has(button)).toBe(true);
      expect(used.has(center)).toBe(false);
      expect(slots.filter((loop) => loop.every((v) => holes.source[v - base] === center))).toHaveLength(1);
    }
  });

  it.each(shirts)('衬衫的袖山与袖窿配长，胸省的两条纸样边等长且缝成同一条线（%s %s）', (figure, fit) => {
    const spec = garmentSpec('shirt', fit, figure);
    const frames = patternFrames(FIGURES.upper[figure]);
    const draft = draftGarment(spec, new BodyShape(frames.figure).setPose(frames), frames);
    const sewn = sew(draft, spec.cell);
    for (const side of ['L', 'R']) {
      for (const part of ['front', 'back']) {
        const lengths = seamSegments(sewn, `armhole-${part}-${side}`).map((edge) => edge.reduce((a, b) => a + b, 0));
        expect(lengths).toHaveLength(2);
        // 弧线按网格的边取弦，动作用的网格边长三厘米多，两边的弦各差不到一毫米
        expect(Math.abs(lengths[0] - lengths[1])).toBeLessThan(0.0015);
      }
      const dart = seamSegments(sewn, `dart-${side}`);
      expect(dart).toHaveLength(figure === 'female' ? 2 : 0);
      if (dart.length) dart[0].forEach((length, i) => expect(length).toBeCloseTo(dart[1][i], 6));
    }
  });

  it.each(shirts)('衬衫前片与门襟逐段等长，胸前不预收褶（%s %s）', (figure, fit) => {
    const spec = garmentSpec('shirt', fit, figure);
    const frames = patternFrames(FIGURES.upper[figure]);
    const sewn = sew(draftGarment(spec, new BodyShape(frames.figure).setPose(frames), frames), spec.cell);
    for (const side of ['L', 'R']) {
      const name = `front-edge-${side}`;
      const line = sewn.curves.get(name)!;
      const pieces = seamSegments(sewn, name);
      expect(pieces).toHaveLength(2);
      // 只核对总长会漏掉胸前缩短、腰间补长的情况。
      for (const lengths of pieces) lengths.forEach((length, i) => {
        expect(length).toBeCloseTo(sewn.points[line[i]].distanceTo(sewn.points[line[i + 1]]), 6);
      });
    }
  });

  it.each(Object.values(DETAIL))('后腰省在纸样上张开，缝合时逐段等长，细分后省尖仍对准袋口（精度 %s）', (detail) => {
    const spec = remeshed(specOf('trousers'), detail) as TrousersSpec;
    const sewn = sewnTrousers(spec), mesh = buildGarment(spec);
    const surface = new ClothSurface(mesh, spec.fabric.thickness);
    for (const name of ['dart-R', 'dart-L']) {
      const line = sewn.curves.get(name)!;
      const edges = seamSegments(sewn, name);
      expect(edges).toHaveLength(2);
      for (const edge of edges) edge.forEach((length, i) => {
        expect(length).toBeCloseTo(sewn.points[line[i]].distanceTo(sewn.points[line[i + 1]]), 6);
      });
      const { vertices, uv } = sewn.panels.find((p) => p.vertices.includes(line.at(-1)!))!;
      const a = 2 * vertices.indexOf(line[0]), b = 2 * vertices.lastIndexOf(line[0]);
      expect(Math.hypot(uv[a] - uv[b], uv[a + 1] - uv[b + 1])).toBeCloseTo(0.02, 6);
      // 省边在纸样上折返，在布面上终止。若两边分别平滑，省尖附近的袋口会被拉弯。
      const tip = 2 * mesh.cut.vertex.indexOf(line.at(-1)!);
      expect(surface.cut.uv.slice(tip, tip + 2)).toEqual(mesh.cut.uv.slice(tip, tip + 2));
    }
  });

  it('袋布下沿可滑动，内部独立受力', () => {
    const spec = specOf('trousers') as TrousersSpec;
    const { curves } = sewnTrousers(spec);
    const shell = buildGarment(spec), lined = shell.lined!;
    expect(selfCrossings(lined.positions, lined.index)).toHaveLength(0);
    const seams = ['side-R', 'side-L'];
    // 动作用的网格布点比门襟还疏，门襟里片的点全在缝线上，没有能独立活动的布面，不单独成片
    const pieces = new Set(lined.panel.subarray(shell.panel.length));
    expect(pieces.size).toBe(seams.length);
    const free = (v: number) => v >= shell.pinned.length && !lined.pinned[v];
    for (const panel of pieces) {
      const index = lined.index.subarray(3 * lined.panel.indexOf(panel), 3 * (lined.panel.lastIndexOf(panel) + 1));
      const rim = new Set(openings(index).flat());
      const seam = seams.find((name) => curves.get(name)!.some((v) => !shell.pinned[v] && rim.has(v)))!;
      expect(seam).toBeDefined();
      expect([...rim].some((v) => shell.pinned[v])).toBe(true);
      expect([...rim].some(free)).toBe(true);
      expect(index.some((v) => free(v) && !rim.has(v))).toBe(true);
      seams.splice(seams.indexOf(seam), 1);
    }
  });

  it.each(Object.values(DETAIL))('西裤挺缝两侧的内区网格没有偏长的对角线（精度 %s）', (detail) => {
    const spec = remeshed(specOf('trousers'), detail) as TrousersSpec;
    const { panels } = sewnTrousers(spec);
    const halves = panels.filter(({ outline }) => outline.runs.some((run) => run.fold));
    expect(halves).toHaveLength(8);
    for (const { triangles, outline, uv } of halves) {
      const length = (a: number, b: number) => Math.hypot(uv[2 * a] - uv[2 * b], uv[2 * a + 1] - uv[2 * b + 1]);
      let worst = 0;
      for (let t = 0; t < triangles.length; t += 3) {
        const [a, b, c] = triangles.slice(t, t + 3);
        // 贴着轮廓的点按缝长配对，只有内部能自由铺格。
        if (2 * Math.min(a, b, c) < outline.points.length) continue;
        const edges = [length(a, b), length(b, c), length(c, a)];
        worst = Math.max(worst, Math.max(...edges) / Math.min(...edges));
      }
      // 方格剖分的长短边比为 √2。允许直丝采样取整造成的小幅差异。
      expect(worst).toBeGreaterThanOrEqual(1);
      expect(worst).toBeLessThan(1.05);
    }
  });

  it('西裤挺缝沿直丝，后裆长于前裆，后片宽于前片，内外缝对齐', () => {
    const spec = specOf('trousers') as TrousersSpec;
    const sewn = sewnTrousers(spec);
    const measure = (name: string) => seamSegments(sewn, name).map((lengths) => lengths.reduce((a, b) => a + b, 0));
    expect(Math.min(...measure('rise-back'))).toBeGreaterThan(Math.max(...measure('rise-front')));
    for (const side of ['R', 'L']) {
      // 挺缝只分网格。两边的纱线方向和逐段原长都应相同，不能靠缝合拉齐。
      for (const face of ['front', 'back']) {
        const name = `crease-${face}-${side}`;
        const halves = seamSegments(sewn, name);
        expect(halves).toHaveLength(2);
        expect(halves[0]).toEqual(halves[1]);
        const line = sewn.curves.get(name)!;
        for (const { vertices, uv } of sewn.panels) {
          if (!vertices.includes(line[0]) || !vertices.includes(line.at(-1)!)) continue;
          const across = line.map((v) => uv[2 * vertices.indexOf(v)]);
          expect(Math.max(...across) - Math.min(...across)).toBe(0);
        }
      }
      for (const seam of ['side', 'inseam']) {
        const [a, b] = measure(`${seam}-${side}`);
        expect(Math.abs(a - b)).toBeLessThan(spec.cell);
      }
      const hem = (panel: string) => measure(`hem-${panel}-in-${side}`)[0] + measure(`hem-${panel}-out-${side}`)[0];
      expect(hem('front')).toBeLessThan(hem('back'));
    }
  });

  it('调节百褶裙长度时保留布幅、腰头和每道折痕，最长裙摆仍有褶底', () => {
    const base = specOf('pleated') as PleatedSpec;
    const original = meshOf('pleated');
    for (const cm of [PLEATED_LENGTH.min, PLEATED_LENGTH.max]) {
      const mesh = buildGarment(resizePleats(base, cm));
      const [waist, skirt] = mesh.sheet.outlines;
      const span = (points: Float32Array, axis: number) => {
        const values = points.filter((_, i) => i % 2 === axis);
        return Math.max(...values) - Math.min(...values);
      };
      expect(span(waist.points, 0)).toBeCloseTo(span(original.sheet.outlines[0].points, 0), 5);
      expect(span(skirt.points, 1)).toBeCloseTo(cm / 100, 5);
      expect(span(skirt.points, 0)).toBeCloseTo(base.pleats * base.pitch, 5);
      // 网格疏密切换时，内外折痕都应从腰头连到裙摆，不能在过渡行断开或合并。
      const next = new Map(mesh.folds.map((fold) => [fold.a, fold]));
      const starts = mesh.folds.filter(({ a }) => mesh.pinned[a]);
      expect(starts).toHaveLength(2 * base.pleats);
      for (const { a, angle } of starts) {
        let v = a;
        for (let row = 0; row < skirt.runs[0].segments; row++) {
          const fold = next.get(v)!;
          expect(fold.angle).toBe(angle);
          next.delete(v);
          v = fold.b;
        }
      }
      expect(next.size).toBe(0);
      expect(selfCrossings(mesh.positions, mesh.index)).toHaveLength(0);
    }
  });

  it.each(['pleated', 'trousers'] as const)('线稿在每段熨线两侧区分折面，普通裁片接缝和未熨的部分没有跳变（%s）', (kind) => {
    const mesh = meshOf(kind);
    const surface = new ClothSurface(mesh, specOf(kind).fabric.thickness);
    const ids = surface.foldIds(FABRIC_ID + 1);
    const { index, vertex } = surface.cut;
    // 同一布料顶点的所有裁片副本，包含折痕两侧和 UV 接缝两侧。
    const labels = new Map<number, Set<number>>();
    vertex.forEach((v, i) => {
      if (!labels.has(v)) labels.set(v, new Set());
      labels.get(v)!.add(ids[i]);
    });
    // 每条原始网格边都有一个细分中点。只有真正熨出的边才允许这个点在两侧编号不同。
    const edge = (a: number, b: number) => Math.min(a, b) * mesh.positions.length + Math.max(a, b);
    const pressed = new Set(mesh.folds.filter((f) => f.angle !== 0).map(({ a, b }) => edge(a, b)));
    const marked = new Set<number>();
    // 停稳后要加密的衣服显示时细分两次，第一次的中点是第二次里另一个三角形的角
    const midpointAt = index.length === 16 * mesh.index.length ? (t: number, k: number) => 16 * t + 12 * k + 3 : (t: number, k: number) => 4 * t + 3 * k + 1;
    for (let t = 0; t < mesh.index.length; t += 3) {
      for (let k = 0; k < 3; k++) {
        const midpoint = vertex[index[midpointAt(t, k)]];
        if (labels.get(midpoint)!.size > 1) marked.add(edge(mesh.index[t + k], mesh.index[t + (k + 1) % 3]));
      }
    }
    expect(marked).toEqual(pressed);
    if (kind === 'pleated') {
      // 相邻外褶之间的褶底会被遮住，露出的两个面也必须有独立编号。
      expect(new Set(ids).size).toBe(2 * (specOf(kind) as PleatedSpec).pleats + 1);
    }
  });

  it.each(BOTTOM_KINDS)('腰头开口从上沿到下沿，展开时不会斜穿后中缝（%s）', (kind) => {
    const { sheet } = meshOf(kind);
    const { waist } = garmentSpec(kind, 'regular', 'female') as BottomSpec;
    const [u, v, endU, endV] = sheet.outlines[0].marks[0].points;
    expect(Math.abs(endU - u)).toBeLessThan(waist.width / 2);
    expect(Math.abs(endV - v)).toBeCloseTo(waist.width, 2);
  });

  it.each(GARMENT_KINDS)('网格的边长均匀，布料模拟各处软硬一致（%s）', (kind) => {
    const mesh = meshOf(kind);
    // 按裁片上的长度量：平面裁剪的衣服挂上人台时，初始位置的边长不等于布料的边长
    measureEdges(mesh.positions, mesh, (_, __, ___, rest) => expect(rest).toBeLessThan(3 * mesh.cell));
  });
});
