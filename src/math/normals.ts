/**
 * 面积加权的顶点法线（三角形逆时针朝外），写入 out。布料每帧都要重算几万个三角形，所以直接在数组上算。
 * groups：各个角属于哪一条法线（normalGroups），默认每个顶点一条
 */
export function vertexNormals(positions: Float32Array, index: Uint32Array, out: Float32Array<ArrayBuffer>, groups: Uint32Array = index): Float32Array<ArrayBuffer> {
  out.fill(0);
  for (let t = 0; t < index.length; t += 3) {
    const a = index[t] * 3, b = index[t + 1] * 3, c = index[t + 2] * 3;
    const ux = positions[b] - positions[a], uy = positions[b + 1] - positions[a + 1], uz = positions[b + 2] - positions[a + 2];
    const vx = positions[c] - positions[a], vy = positions[c + 1] - positions[a + 1], vz = positions[c + 2] - positions[a + 2];
    const nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
    for (let k = 0; k < 3; k++) {
      const o = groups[t + k] * 3;
      out[o] += nx;
      out[o + 1] += ny;
      out[o + 2] += nz;
    }
  }
  for (let o = 0; o < out.length; o += 3) {
    const length = Math.sqrt(out[o] ** 2 + out[o + 1] ** 2 + out[o + 2] ** 2) || 1;
    out[o] /= length;
    out[o + 1] /= length;
    out[o + 2] /= length;
  }
  return out;
}
