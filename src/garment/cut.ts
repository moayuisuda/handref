/**
 * 裁片图：一件衣服的各片裁片（展平的平面，米）互不重叠地排在一张平面上。
 * 既是布料的静止形状（ClothSolver 取边长、面积），也是渲染的 UV：缝线、明线画在这张图上（SeamTexture）。
 */
export interface Cut {
  /** 裁片顶点 → 布料顶点：缝线上的布料顶点在两片裁片上各有一个裁片顶点 */
  vertex: Uint32Array;
  /** 三角形（裁片顶点的下标），与布料网格的三角形一一对应 */
  index: Uint32Array;
  /** 裁片顶点的坐标（米） */
  uv: Float32Array;
}

/** 一片裁片的轮廓（闭合折线，每点 2 个数，米）与组成它的各段线 */
export interface CutOutline {
  points: Float32Array;
  /** 从第 start 个点起的 segments 段为一条线；stitched：沿这条线的内侧压一道明线；lapped：这条线不是缝线，是一片盖在另一片上的边；fold：不是缝线，是熨出的一道折痕 */
  runs: { start: number; segments: number; stitched: boolean; lapped: boolean; fold: boolean; dart?: boolean }[];
  /** 羽绒服绗线的基准高度（v）：绗线是裁片上的横线，离它 spacing 的整数倍；这一片不绗缝为 null */
  quilt: number | null;
  /** 皮带上打的扣眼：半径（米）与各个中心（每个 2 个数）；没有为 null */
  holes: { radius: number; centers: Float32Array } | null;
  /** 布面上缝着的东西：袋口、省道、门襟的线 */
  marks: Mark[];
}

/** 裁片上的一条线（折线，每点 2 个数，米）：groove 压出一道缝的凹痕；stitched 缝着一道明线 */
export interface Mark {
  points: Float32Array;
  groove: boolean;
  stitched: boolean;
}

/** 羽绒服的绗缝：相邻绗线的间距与绗线之间鼓起的高度（米） */
export interface Quilting {
  spacing: number;
  puff: number;
}

/** 裁片图的大小（米）与各片的轮廓 */
export interface CutSheet {
  size: [number, number];
  outlines: CutOutline[];
  /** 没有绗缝的衣服为 null */
  quilting: Quilting | null;
}

/** 裁片之间、裁片与图边之间的空隙（米）：缝线画不到相邻的裁片上，也留出贴图逐级缩小时的余量 */
const GAP = 0.02;
/** 排料的最小宽度（米） */
const SHEET_WIDTH = 2;

/**
 * 排料：各片按高度从大到小一排一排放（shelf packing），每片的坐标 uv 与轮廓平移到自己的位置。
 * 原点一角是空白，没有 UV 的部件（纽扣）取到的就是没有缝线的布面
 */
export function layOut(pieces: { uv: Float32Array; outline: CutOutline }[], quilting: Quilting | null): CutSheet {
  const boxes = pieces.map((piece) => {
    const box = [Infinity, Infinity, -Infinity, -Infinity];
    const { uv } = piece;
    for (let i = 0; i < uv.length; i += 2) {
      box[0] = Math.min(box[0], uv[i]);
      box[1] = Math.min(box[1], uv[i + 1]);
      box[2] = Math.max(box[2], uv[i]);
      box[3] = Math.max(box[3], uv[i + 1]);
    }
    return { piece, minU: box[0], minV: box[1], width: box[2] - box[0], height: box[3] - box[1] };
  });
  let x = GAP, y = GAP, row = 0, right = 0;
  for (const { piece, minU, minV, width, height } of boxes.sort((a, b) => b.height - a.height)) {
    if (x > GAP && x + width + GAP > SHEET_WIDTH) {
      x = GAP;
      y += row + GAP;
      row = 0;
    }
    for (const points of [piece.uv, piece.outline.points, piece.outline.holes?.centers ?? [], ...piece.outline.marks.map((mark) => mark.points)]) {
      for (let i = 0; i < points.length; i += 2) {
        points[i] += x - minU;
        points[i + 1] += y - minV;
      }
    }
    if (piece.outline.quilt !== null) piece.outline.quilt += y - minV;
    x += width + GAP;
    right = Math.max(right, x);
    row = Math.max(row, height);
  }
  return { size: [right, y + row + GAP], outlines: pieces.map((p) => p.outline), quilting };
}
