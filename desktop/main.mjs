import { app, BrowserWindow, session, shell } from 'electron';
import { join } from 'node:path';
import { origin, serveSite } from './site.mjs';

function openWindow() {
  const win = new BrowserWindow({
    width: 1220,
    height: 840,
    autoHideMenuBar: true,
    backgroundColor: '#f1f2f4',
    webPreferences: { sandbox: true, contextIsolation: true, nodeIntegration: false },
  });
  // Links to the author and third-party credits belong in the user's browser.
  win.webContents.on('will-navigate', (event) => {
    const url = new URL(event.url);
    if (url.origin === origin) return;
    event.preventDefault();
    if (url.protocol === 'https:') void shell.openExternal(url.href);
  });
  win.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
  void win.loadURL(origin + '/');
}

// Electron waits for the ESM entry point to finish before it emits ready.
app.whenReady().then(async () => {
  const site = app.isPackaged ? join(process.resourcesPath, 'site') : join(import.meta.dirname, '../dist');
  const profile = session.defaultSession;
  profile.protocol.handle('https', await serveSite(site));
  profile.setPermissionCheckHandler((contents, permission, requestingOrigin, details) =>
    permission === 'media' && requestingOrigin === origin && details.mediaType === 'video');
  profile.setPermissionRequestHandler((contents, permission, respond, details) => {
    respond(permission === 'media' && details.isMainFrame && new URL(details.requestingUrl).origin === origin &&
      details.mediaTypes?.length === 1 && details.mediaTypes[0] === 'video');
  });

  openWindow();
  app.on('activate', () => {
    if (!BrowserWindow.getAllWindows().length) openWindow();
  });
  app.on('window-all-closed', () => {
    if (process.platform !== 'darwin') app.quit();
  });
});
