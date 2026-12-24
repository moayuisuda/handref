/** p 陷进 normal 朝外的表面 depth 深：推出来，这一子步沿表面的滑动按库仑摩擦抵消。drift：表面自己这一子步的位移 */
fn rest(p: vec3f, from_: vec3f, normal: vec3f, depth: f32, drift: vec3f) -> vec3f {
  let out = p + normal * depth;
  let moved = out - from_ - drift;
  let slide = moved - normal * dot(moved, normal);
  let distance = length(slide);
  if (distance <= 1e-12) { return out; }
  return out - slide * min(1.0, params.friction * depth / distance);
}

/** 长方形坐板的带圆角盒。板面、板边和板底都参与接触，垂下的布能绕过板沿。 */
fn onBoard(p: vec3f, prev: vec3f, top: f32, drift: vec3f) -> vec3f {
  let r = params.boardRound;
  let delta = p - vec3f(0.0, top - params.boardY, params.stoolZ);
  let q = abs(delta) - vec3f(params.boardX, params.boardY, params.boardZ) + r;
  let outside = max(q, vec3f(0.0));
  let d = length(outside);
  let nearest = max(q.x, max(q.y, q.z));
  let depth = params.thickness + r - d - min(nearest, 0.0);
  if (depth <= 0.0) { return p; }
  var n = vec3f(0.0, 1.0, 0.0);
  if (d > 0.0) { n = outside / d; }
  else if (nearest == q.x) { n = vec3f(1.0, 0.0, 0.0); }
  else if (nearest == q.z) { n = vec3f(0.0, 0.0, 1.0); }
  return rest(p, prev, n * sign(delta), depth, drift);
}
