import { measureGirth } from '../../hand/girth';
import type { HandAsset } from '../../hand/HandAsset';
import type { HandFitter } from '../HandFitter';
import type { HandObservation } from '../geometry';
import { orderConstraint, orderEvidence, supported } from './orderFit';
import { orderVote } from './orderVote';
import model from './orderModel.json';

export const decide = orderVote(model);

export function createOrderTracker(asset: HandAsset) {
  const widths = measureGirth(asset);
  const tracks = new WeakMap<HandFitter, Map<number, number>>();
  return (fit: HandFitter, obs: HandObservation, fresh: boolean) => {
    const pairs = orderEvidence(obs, widths, decide);
    const previous = fresh ? undefined : tracks.get(fit);
    const next = supported(pairs, previous ?? new Map());
    tracks.set(fit, next);
    return orderConstraint(fit, obs, pairs, p => next.get(p.finger) === p.sign ? p.sign : 0)?.applyConstraint;
  };
}
