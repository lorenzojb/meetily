use tauri::{command, AppHandle, Emitter, Runtime};

use super::state;

#[command]
pub async fn diarization_init<R: Runtime>(app: AppHandle<R>) -> Result<(), String> {
    let app2 = app.clone();
    tauri::async_runtime::spawn_blocking(move || state::init(&app2))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

#[command]
pub fn diarization_is_ready() -> bool {
    state::is_ready()
}

#[command]
pub fn diarization_get_names() -> std::collections::HashMap<String, String> {
    state::names()
}

#[command]
pub async fn diarization_rename_speaker<R: Runtime>(
    app: AppHandle<R>,
    speaker_id: String,
    display_name: String,
) -> Result<(), String> {
    state::rename(&speaker_id, &display_name);
    app.emit(
        "speaker-renamed",
        serde_json::json!({ "speakerId": speaker_id, "displayName": display_name }),
    )
    .map_err(|e| e.to_string())
}
