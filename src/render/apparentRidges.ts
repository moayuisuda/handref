/**
 * Judd 等人的 Apparent Ridges，用屏幕上的可见法线场估计。
 * 第一遍求法线对屏幕位置的最大变化率及方向，第二遍沿该方向找局部峰值。
 * 采样尺度用 CSS 像素表示，独立于笔画宽度和设备像素比。
 */
export const RIDGE_FIELD = /* glsl */ `
  uniform sampler2D tNormal;
  uniform vec2 ridgeStep;
  varying vec2 vUv;

  // 成对采样。折面交界和外轮廓单独描边，求导时不跨过边界。
  vec3 difference(vec2 offset, float id, inout bool continuous) {
    vec4 a = texture2D(tNormal, vUv + offset);
    vec4 b = texture2D(tNormal, vUv - offset);
    continuous = continuous && sameSurface(a.a, id) && sameSurface(b.a, id);
    return a.rgb - b.rgb;
  }

  void main() {
    vec4 center = texture2D(tNormal, vUv);
    gl_FragColor = vec4(0.0);
    if (!isFabric(center.a)) return;

    // Sobel 差分沿切向平滑，降低三角网格插值和法线量化对峰值的干扰。
    vec2 x = vec2(ridgeStep.x, 0), y = vec2(0, ridgeStep.y);
    bool continuous = true;
    vec3 across = difference(x + y, center.a, continuous);
    vec3 along = difference(x - y, center.a, continuous);
    vec3 dx = 0.5 * (across + along) + difference(x, center.a, continuous);
    vec3 dy = 0.5 * (across - along) + difference(y, center.a, continuous);
    if (!continuous) return;

    // 法线雅可比 J 的最大奇异值和右奇异向量，由 2×2 的 JᵀJ 直接求出。
    float a = dot(dx, dx), b = dot(dx, dy), c = dot(dy, dy);
    // 方向和反方向表示同一条轴。存二倍角以便双线性插值，向量长度表示主方向的显著性。
    vec2 axis = vec2(a - c, 2.0 * b);
    float lambda = 0.5 * (a + c + length(axis));
    gl_FragColor = vec4(axis / max(lambda, 1e-6) * 0.5 + 0.5, sqrt(lambda) * 0.5, 1.0);
  }
`;

export const RIDGE_LINE = /* glsl */ `
  uniform sampler2D tRidge;
  uniform vec2 ridgeStep;

  float ridgeLine(vec2 uv, float width) {
    vec4 field = texture2D(tRidge, uv);
    float q = field.b * 2.0;
    if (q * q <= creaseRange.x || field.a < 0.99) return 0.0;
    vec2 axis = field.rg * 2.0 - 1.0;
    float prominence = length(axis);
    if (prominence < 0.2) return 0.0;
    // 由二倍角还原主方向。沿此方向比较两侧曲率，越过轮廓的样本不参与判峰。
    float cosine = clamp(axis.x / prominence, -1.0, 1.0);
    vec2 direction = sqrt(0.5 * vec2(1.0 + cosine, 1.0 - cosine));
    if (axis.y < 0.0) direction.y *= -1.0;
    vec2 offset = direction * ridgeStep;
    vec2 left = texture2D(tRidge, uv - offset).ba;
    vec2 right = texture2D(tRidge, uv + offset).ba;
    if (min(left.y, right.y) < 0.5) return 0.0;
    // 边界处双线性插值会混入无效像素，按有效权重还原曲率，避免轮廓内侧重复描线。
    left.x /= left.y;
    right.x /= right.y;

    // 三点抛物线拟合峰顶到本像素的距离。宽缓的等曲率区域不铺黑。
    float bend = 2.0 * (q - left.x - right.x);
    if (bend <= 0.0) return 0.0;
    float radius = length(offset * vec2(textureSize(tNormal, 0)));
    float distance = radius * abs(right.x - left.x) / bend;
    float stroke = clamp(width + 0.5 - distance, 0.0, 1.0);
    float strength = smoothstep(creaseRange.x, creaseRange.y, q * q);
    return stroke * strength * smoothstep(0.04, 0.2, bend / q) * smoothstep(0.2, 0.6, prominence);
  }
`;
