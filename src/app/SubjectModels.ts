import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { downloadFiles, publicFile } from '../core/download';
import { buildHandAsset, type HandAsset } from '../hand/HandAsset';
import type { Subject } from '../state';
import { buildLegForm, type LegForm } from '../torso/dressForm';

/** 上装由参数生成。手与下装只保留已解析成功的模型，切换时取消尚未完成的下载。 */
export class SubjectModels {
  private handAsset?: HandAsset;
  private legForm?: LegForm;
  private request?: AbortController;

  get hand(): HandAsset {
    if (!this.handAsset) throw new Error('Hand model is not ready');
    return this.handAsset;
  }

  get legs(): LegForm {
    if (!this.legForm) throw new Error('Leg model is not ready');
    return this.legForm;
  }

  /** 只有最新的一次选择可以切换画面或报告错误。 */
  async prepare(subject: Subject): Promise<boolean> {
    this.request?.abort();
    this.request = undefined;
    if (subject === 'upper' || (subject === 'hands' ? this.handAsset : this.legForm)) return true;
    const request = new AbortController();
    this.request = request;
    try {
      const model = publicFile(subject === 'hands' ? 'models/hand-right.glb' : 'models/legs.glb');
      const [bytes] = await downloadFiles([model], undefined, request.signal);
      const { scene } = await new GLTFLoader().parseAsync(bytes.buffer, '');
      if (request.signal.aborted) return false;
      if (subject === 'hands') this.handAsset = buildHandAsset(scene);
      else this.legForm = buildLegForm(scene);
      return true;
    } catch (error) {
      if (request.signal.aborted) return false;
      throw error;
    } finally {
      if (this.request === request) this.request = undefined;
    }
  }
}
