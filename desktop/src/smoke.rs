// Compiled only for the local desktop check. Never write to the user's saved poses or Downloads.
use std::{env, path::PathBuf};
use tauri::{webview::WebviewWindowBuilder, App, Manager, Wry};

pub fn capture(path: &mut PathBuf) {
    *path = PathBuf::from(env::var_os("HANDREF_TEST_DIR").unwrap()).join("capture.png");
}

pub fn instrument(
    window: WebviewWindowBuilder<'_, Wry, App>,
) -> WebviewWindowBuilder<'_, Wry, App> {
    let window = window.profile_identifier(*b"HandRefTestStore");
    let phase = env::var("HANDREF_TEST_PHASE").unwrap();
    window
        .initialization_script(format!("window.testPhase = '{phase}';"))
        .on_document_title_changed(|view, title| {
            if let Some(message) = title.strip_prefix("test:") {
                println!("{message}");
                if message == "passed" || message.starts_with("failed") {
                    view.app_handle().exit(i32::from(message != "passed"));
                }
            }
        })
}
