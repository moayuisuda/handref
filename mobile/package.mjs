import { execFileSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs';

// Android only installs an update signed with the same key as the installed app.
if (!existsSync('android/keystore.properties')) throw Error('Add android/keystore.properties with the release key. See the README.');
execFileSync('./gradlew', ['assembleRelease'], { cwd: 'android', stdio: 'inherit' });

const release = 'android/app/build/outputs/apk/release/';
const { elements: [{ outputFile, versionName }] } = JSON.parse(readFileSync(release + 'output-metadata.json'));
// The release in the download address already carries the version, and the README links to the latest one by file name.
const file = 'HandRef-android.apk';
mkdirSync('out', { recursive: true });
copyFileSync(release + outputFile, 'out/' + file);
console.log('Packaged', file, versionName);
