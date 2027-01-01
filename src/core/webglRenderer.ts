let renderer: string | undefined;

/** 浏览器正在用的显卡型号。WebGPU 用不了时只能从 WebGL 得知。打开页面期间不会变，只查一次 */
export function webglRenderer(): string {
  return (renderer ??= queryRenderer());
}

function queryRenderer(): string {
  const gl = document.createElement('canvas').getContext('webgl2');
  if (!gl) return 'webgl2 missing';
  const info = gl.getExtension('WEBGL_debug_renderer_info');
  const name = String(gl.getParameter(info ? info.UNMASKED_RENDERER_WEBGL : gl.RENDERER));
  // 浏览器限制同时存在的上下文数量，用完立即归还
  gl.getExtension('WEBGL_lose_context')?.loseContext();
  return name;
}

/** 浏览器有没有用上真的显卡。关了硬件加速、没装驱动时，只剩系统或浏览器自带的软件显卡 */
export const usesRealGpu = (): boolean => !/Basic Render|SwiftShader|webgl2 missing/.test(webglRenderer());
