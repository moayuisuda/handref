#![cfg_attr(
    all(windows, not(debug_assertions), not(feature = "smoke")),
    windows_subsystem = "windows"
)]

use tauri::webview::{DownloadEvent, NewWindowResponse, WebviewWindowBuilder};

#[cfg(feature = "smoke")]
mod smoke;

// Both origins serve the same embedded files. External links belong in the system browser.
fn navigate(url: &tauri::Url) -> bool {
    match (url.scheme(), url.host_str()) {
        ("tauri", Some("localhost")) | ("https", Some("tauri.localhost")) => true,
        ("https", _) => {
            if let Err(error) = open::that_detached(url.as_str()) {
                eprintln!("Unable to open link: {error}");
            }
            false
        }
        _ => false,
    }
}

fn main() {
    tauri::Builder::default()
        .setup(|app| {
            let version = app.package_info().version.to_string();
            let window = WebviewWindowBuilder::from_config(app, &app.config().app.windows[0])?
                .title(format!("HandRef v{version}"))
                .initialization_script(format!("window.handrefVersion = '{version}';"))
                .on_navigation(navigate)
                .on_new_window(|_, _| NewWindowResponse::Deny)
                // WKWebView cancels <a download> unless a handler is registered.
                .on_download(|_, event| {
                    if let DownloadEvent::Requested { url, destination } = event {
                        #[cfg(feature = "smoke")]
                        smoke::capture(destination);
                        return url.scheme() == "blob" && destination.is_absolute();
                    }
                    true
                });
            #[cfg(feature = "smoke")]
            let window = smoke::instrument(window);
            window.build()?;
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("Failed to start HandRef");
}
