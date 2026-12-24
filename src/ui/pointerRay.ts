import { Raycaster, Vector2, type PerspectiveCamera } from 'three';

const ray = new Raycaster();
const pointer = new Vector2();

/** 用画布或覆盖它的关节层的实际边界换算指针坐标。 */
export function pointerRay(element: Element, camera: PerspectiveCamera, e: PointerEvent): Raycaster {
  const { left, top, width, height } = element.getBoundingClientRect();
  ray.setFromCamera(pointer.set(2 * (e.clientX - left) / width - 1, 1 - 2 * (e.clientY - top) / height), camera);
  return ray;
}
