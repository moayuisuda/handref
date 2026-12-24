import { HandFitter } from '../../src/tracking/HandFitter';
import { asset, candidates } from './fit';
import { depthEvidence, patch } from './samples';
import { freiCases } from './freiCases';

export { dir } from './freiCases';
export const cases = freiCases().map(({ index, focal, camera, obs, pair, dz }) => {
  const fit = new HandFitter(asset);
  fit.solve(obs, 0);
  return { index, focal, ...depthEvidence(obs, pair), ...patch(obs, pair, camera),
    finger: pair.finger, dz, ...candidates(fit, pair) };
});
