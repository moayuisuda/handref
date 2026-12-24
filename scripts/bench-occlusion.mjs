import { runnerImport } from 'vite';

const [, , task, ...recordings] = process.argv;
if (task === 'recording' && recordings.length) {
  const { module } = await runnerImport('/bench/occlusion/recordings.ts');
  for (const path of recordings) module.reportRecording(path);
} else if (task === 'photos' && !recordings.length) {
  await runnerImport('/bench/occlusion/compare.ts');
} else {
  console.error('Usage: npm run bench-recording -- <recording.json> [...] or npm run bench-occlusion');
  process.exitCode = 1;
}
