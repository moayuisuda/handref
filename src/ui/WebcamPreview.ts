import type { HandTracker, TrackingFrame } from '../tracking/HandTracker';
import { h } from './controls';

/** 小窗的最大尺寸（CSS 像素）：横向画面以宽为准，手机竖屏的竖向画面以高为准 */
const PREVIEW_BOX = { width: 240, height: 180 };

/** 左下角的摄像头小窗：画面 + 检测到的关键点连线，用来确认追踪是否正常 */
export class WebcamPreview {
  readonly element: HTMLElement;
  private readonly canvas = h('canvas');
  private readonly ctx = this.canvas.getContext('2d')!;
  /** 关键点连线用界面的主题色（取自样式表，颜色只定义在一处） */
  private readonly lineColor = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim();

  constructor(private readonly video: HTMLVideoElement) {
    this.element = h('div', { class: 'webcam' }, this.canvas);
    this.element.hidden = true;
  }

  set visible(v: boolean) {
    this.element.hidden = !v;
  }

  /** 画面与关键点都左右镜像，像照镜子一样 */
  draw(frame: TrackingFrame, connections: HandTracker['connections']): void {
    const { canvas, ctx } = this;
    // 显示尺寸放进小窗框内；画布按屏幕像素密度绘制，高分屏上不发虚
    const fit = Math.min(PREVIEW_BOX.width / frame.width, PREVIEW_BOX.height / frame.height);
    const [width, height] = [Math.round(frame.width * fit), Math.round(frame.height * fit)];
    const scale = fit * devicePixelRatio;
    // 只在尺寸变化（如手机转屏）时重设画布，避免每帧重新分配
    const [pixelWidth, pixelHeight] = [Math.round(width * devicePixelRatio), Math.round(height * devicePixelRatio)];
    if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
      [canvas.width, canvas.height] = [pixelWidth, pixelHeight];
      canvas.style.width = `${width}px`;
    }

    ctx.save();
    ctx.translate(canvas.width, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(this.video, 0, 0, canvas.width, canvas.height);
    ctx.lineWidth = 2 * devicePixelRatio;
    ctx.strokeStyle = this.lineColor;
    for (const hand of frame.hands) {
      ctx.beginPath();
      for (const { start, end } of connections) {
        ctx.moveTo(hand.image[start].x * scale, hand.image[start].y * scale);
        ctx.lineTo(hand.image[end].x * scale, hand.image[end].y * scale);
      }
      ctx.stroke();
    }
    ctx.restore();
  }
}
