#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod models;
mod proxy;
mod ui;

use std::sync::Arc;

use egui::Vec2;

fn main() -> eframe::Result<()> {
    let runtime = Arc::new(
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .expect("Не удалось инициализировать Tokio runtime"),
    );

    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("OpenCode NoStream Proxy")
            .with_inner_size(Vec2::new(1280.0, 800.0))
            .with_min_inner_size(Vec2::new(900.0, 560.0)),
        ..Default::default()
    };

    eframe::run_native(
        "OpenCode NoStream Proxy",
        native_options,
        Box::new(move |_cc| Ok(Box::new(ui::ProxyApp::new(Arc::clone(&runtime))))),
    )
}
