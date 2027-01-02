/** 布点附近的一个表面：朝外的法线，点陷进去多深（离开时为负），表面自己这一子步的位移 */
struct Surface {
  normal: vec3f,
  depth: f32,
  drift: vec3f,
}

const NOWHERE = -1e3;

/** 长方形坐板的带圆角盒。板面、板边和板底都参与接触，垂下的布能绕过板沿。 */
fn boardSurface(p: vec3f, top: f32, drift: vec3f) -> Surface {
  let r = params.boardRound;
  let delta = p - vec3f(0.0, top - params.boardY, params.stoolZ);
  let q = abs(delta) - vec3f(params.boardX, params.boardY, params.boardZ) + r;
  let outside = max(q, vec3f(0.0));
  let d = length(outside);
  let nearest = max(q.x, max(q.y, q.z));
  var n = vec3f(0.0, 1.0, 0.0);
  if (d > 0.0) { n = outside / d; }
  else if (nearest == q.x) { n = vec3f(1.0, 0.0, 0.0); }
  else if (nearest == q.z) { n = vec3f(0.0, 0.0, 1.0); }
  return Surface(n * sign(delta), params.thickness + r - d - min(nearest, 0.0), drift);
}

/** 圆凳（竖直的圆柱，上沿倒圆角）；有坐板时是板下的立柱 */
fn columnSurface(p: vec3f, top: f32, drift: vec3f) -> Surface {
  let board = params.boardRound > 0.0;
  let columnTop = select(top, top - 2.0 * params.boardY, board);
  let r = select(params.stoolRound, 0.0, board);
  let axis = vec2f(p.x, p.z - params.stoolZ);
  let d = length(axis);
  let outward = axis / max(d, 1e-9);
  let q = vec2f(d - params.stoolRadius + r, p.y - columnTop + r);
  let corner = length(max(q, vec2f(0.0)));
  var n = select(vec2f(0.0, 1.0), vec2f(1.0, 0.0), q.x > q.y);
  if (corner > 0.0) { n = max(q, vec2f(0.0)) / corner; }
  return Surface(vec3f(outward.x * n.x, n.y, outward.y * n.x), params.thickness - (corner + min(max(q.x, q.y), 0.0) - r), drift);
}

/** 依次为坐板、凳子、地面。t 为子步在一帧中的位置 */
const SUPPORTS = 3u;
fn supportSurface(k: u32, p: vec3f, t: f32) -> Surface {
  if (k == 2u) { return Surface(vec3f(0.0, 1.0, 0.0), params.floor + params.thickness - p.y, vec3f(0.0)); }
  let top = mix(params.stoolFrom, params.stoolTo, t);
  if (top <= params.floor || (k == 0u && params.boardRound == 0.0)) { return Surface(vec3f(0.0), NOWHERE, vec3f(0.0)); }
  let drift = vec3f(0.0, (params.stoolTo - params.stoolFrom) / params.substeps, 0.0);
  if (k == 0u) { return boardSurface(p, top, drift); }
  return columnSurface(p, top, drift);
}
