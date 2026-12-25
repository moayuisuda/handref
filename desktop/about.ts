import { releases } from './version';

if (window.handrefVersion) {
  const link = document.createElement('a');
  link.className = 'version';
  link.href = releases + '/latest';
  link.textContent = 'v' + window.handrefVersion;
  document.querySelector('.about-nav h1')!.append(link);
}
