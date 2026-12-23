use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use egui::{Color32, CornerRadius, Margin, RichText, ScrollArea, Stroke, TextEdit, Vec2};
use tokio::runtime::Runtime;
use tokio::sync::mpsc;

use crate::models::{
    format_client_base_url, AppConfig, InspectorTab, LogEntry, ProxyMode,
    ReasoningEffortOverride, RequestKind, StatusFilter,
};
use crate::proxy::{start_proxy, ProxyHandle};

const MAX_LOGS: usize = 500;

// Subtle dark palette tuned for developer tools readability.
const COLOR_RUNNING: Color32 = Color32::from_rgb(56, 200, 112);
const COLOR_STOPPED: Color32 = Color32::from_rgb(235, 87, 87);
const COLOR_STREAM_TAG: Color32 = Color32::from_rgb(86, 182, 246);
const COLOR_REPAIR_TAG: Color32 = Color32::from_rgb(88, 210, 178);
const COLOR_PASS_TAG: Color32 = Color32::from_rgb(160, 168, 180);
const COLOR_WARN: Color32 = Color32::from_rgb(245, 180, 75);
const COLOR_MUTED: Color32 = Color32::from_rgb(148, 156, 170);
const COLOR_PANEL_BG: Color32 = Color32::from_rgb(24, 26, 32);
const COLOR_ROW_BG: Color32 = Color32::from_rgb(31, 34, 42);
const COLOR_ROW_SELECTED: Color32 = Color32::from_rgb(42, 62, 88);

pub struct ProxyApp {
    runtime: Arc<Runtime>,
    config: AppConfig,
    config_path_display: String,
    show_api_key: bool,

    proxy_handle: Option<ProxyHandle>,
    status_error: Option<String>,
    toast: Option<(String, Instant)>,

    log_rx: mpsc::UnboundedReceiver<LogEntry>,
    log_tx: mpsc::UnboundedSender<LogEntry>,
    logs: VecDeque<LogEntry>,
    selected_id: Option<u64>,
    status_filter: StatusFilter,
    inspector_tab: InspectorTab,

    theme_initialized: bool,
}

impl ProxyApp {
    pub fn new(runtime: Arc<Runtime>) -> Self {
        let config = AppConfig::load();
        let config_path_display = AppConfig::config_path().display().to_string();
        let (log_tx, log_rx) = mpsc::unbounded_channel();

        Self {
            runtime,
            config,
            config_path_display,
            show_api_key: false,
            proxy_handle: None,
            status_error: None,
            toast: None,
            log_rx,
            log_tx,
            logs: VecDeque::new(),
            selected_id: None,
            status_filter: StatusFilter::All,
            inspector_tab: InspectorTab::ClientRequest,
            theme_initialized: false,
        }
    }

    fn is_running(&self) -> bool {
        self.proxy_handle.is_some()
    }

    fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now()));
    }

    fn save_config(&mut self) {
        if let Err(err) = self.config.save() {
            self.status_error = Some(err);
        }
    }

    fn toggle_proxy(&mut self, ctx: &egui::Context) {
        if let Some(mut handle) = self.proxy_handle.take() {
            handle.stop();
            self.status_error = None;
            self.set_toast("Прокси остановлен");
            return;
        }

        self.save_config();
        match start_proxy(&self.runtime, &self.config, self.log_tx.clone(), ctx.clone()) {
            Ok(handle) => {
                let bound = handle.bound_addr;
                self.proxy_handle = Some(handle);
                self.status_error = None;
                self.set_toast(format!("Прокси запущен на {bound}"));
            }
            Err(err) => {
                self.status_error = Some(err);
            }
        }
    }

    fn drain_logs(&mut self) {
        while let Ok(entry) = self.log_rx.try_recv() {
            let entry_id = entry.id;
            self.logs.push_front(entry);
            while self.logs.len() > MAX_LOGS {
                self.logs.pop_back();
            }
            if self.selected_id.is_none() {
                self.selected_id = Some(entry_id);
            }
        }
    }

    fn apply_theme(&mut self, ctx: &egui::Context) {
        if self.theme_initialized {
            return;
        }
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = COLOR_PANEL_BG;
        visuals.window_fill = COLOR_PANEL_BG;
        visuals.extreme_bg_color = Color32::from_rgb(17, 19, 24);
        visuals.faint_bg_color = Color32::from_rgb(28, 30, 38);
        visuals.widgets.inactive.corner_radius = CornerRadius::same(5);
        visuals.widgets.hovered.corner_radius = CornerRadius::same(5);
        visuals.widgets.active.corner_radius = CornerRadius::same(5);
        visuals.widgets.noninteractive.corner_radius = CornerRadius::same(5);
        ctx.set_visuals(visuals);

        let mut style = (*ctx.style()).clone();
        style.spacing.item_spacing = Vec2::new(8.0, 6.0);
        style.spacing.button_padding = Vec2::new(10.0, 5.0);
        ctx.set_style(style);

        self.theme_initialized = true;
    }

    fn draw_top_controls(&mut self, ctx: &egui::Context) {
        let running = self.is_running();
        let mut config_changed = false;

        egui::TopBottomPanel::top("controls_panel")
            .frame(
                egui::Frame::default()
                    .fill(Color32::from_rgb(20, 22, 28))
                    .inner_margin(Margin::symmetric(14, 10))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(45, 50, 62))),
            )
            .show(ctx, |ui| {
                // Header row: title + live indicator + start/stop button.
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("OpenCode NoStream Proxy")
                            .size(16.0)
                            .strong()
                            .color(Color32::from_rgb(235, 240, 248)),
                    );

                    ui.separator();

                    // Painted status circle (no emoji dependency).
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(12.0, 12.0), egui::Sense::hover());
                    let color = if running { COLOR_RUNNING } else { COLOR_STOPPED };
                    ui.painter().circle_filled(rect.center(), 5.0, color);

                    let status_text = if let Some(ref handle) = self.proxy_handle {
                        format!("Работает ({})", handle.bound_addr)
                    } else {
                        "Остановлен".to_string()
                    };
                    ui.label(RichText::new(status_text).color(color).strong());
                });

                // Place Start/Stop and Toast neatly in a dedicated horizontal control bar.
                ui.add_space(4.0);

                egui::Grid::new("settings_grid")
                    .num_columns(3)
                    .spacing([10.0, 6.0])
                    .show(ui, |ui| {
                        // Row 1: Host URL
                        ui.label(RichText::new("Host URL:").strong());
                        let host_resp = ui.add_enabled(
                            !running,
                            TextEdit::singleline(&mut self.config.host_url)
                                .desired_width(380.0)
                                .hint_text("https://api.openai.com/v1"),
                        );
                        if host_resp.changed() {
                            config_changed = true;
                        }
                        let btn_text = if running {
                            RichText::new("Остановить прокси")
                                .color(Color32::WHITE)
                                .strong()
                        } else {
                            RichText::new("Запустить прокси")
                                .color(Color32::WHITE)
                                .strong()
                        };
                        let btn_fill = if running {
                            Color32::from_rgb(185, 58, 58)
                        } else {
                            Color32::from_rgb(38, 148, 86)
                        };
                        if ui
                            .add_sized(
                                [170.0, 26.0],
                                egui::Button::new(btn_text).fill(btn_fill),
                            )
                            .clicked()
                        {
                            self.toggle_proxy(ctx);
                        }
                        ui.end_row();

                        // Row 2: API Key
                        ui.label(RichText::new("API Key:").strong());
                        ui.horizontal(|ui| {
                            let key_resp = ui.add_enabled(
                                !running,
                                TextEdit::singleline(&mut self.config.api_key)
                                    .password(!self.show_api_key)
                                    .desired_width(292.0)
                                    .hint_text("Пусто = пробрасывать ключ клиента"),
                            );
                            if key_resp.changed() {
                                config_changed = true;
                            }
                            let toggle_label = if self.show_api_key { "Скрыть" } else { "Показать" };
                            if ui
                                .add_sized([80.0, 22.0], egui::Button::new(toggle_label))
                                .clicked()
                            {
                                self.show_api_key = !self.show_api_key;
                            }
                        });
                        if ui
                            .small_button("Файл настроек")
                            .on_hover_text(&self.config_path_display)
                            .clicked()
                        {
                            ctx.copy_text(self.config_path_display.clone());
                            self.set_toast("Путь к config.json скопирован");
                        }
                        ui.end_row();

                        // Row 3: Listen Address + Copy client URL
                        ui.label(RichText::new("Listen Addr:").strong());
                        ui.horizontal(|ui| {
                            let addr_resp = ui.add_enabled(
                                !running,
                                TextEdit::singleline(&mut self.config.listen_addr)
                                    .desired_width(150.0)
                                    .hint_text("127.0.0.1:8787"),
                            );
                            if addr_resp.changed() {
                                config_changed = true;
                            }
                            let client_url = format_client_base_url(&self.config.listen_addr);
                            if ui
                                .button("Копировать URL для клиента")
                                .on_hover_text(format!("Скопировать {client_url}"))
                                .clicked()
                            {
                                ctx.copy_text(client_url.clone());
                                self.set_toast(format!("Скопировано: {client_url}"));
                            }
                        });
                        let client_url_preview = format_client_base_url(&self.config.listen_addr);
                        ui.label(
                            RichText::new(client_url_preview)
                                .monospace()
                                .size(11.5)
                                .color(COLOR_MUTED),
                        );
                        ui.end_row();

                        // Row 4: Mode switcher (Sync -> SSE Emulation vs Stream Repair)
                        ui.label(RichText::new("Mode:").strong());
                        ui.add_enabled_ui(!running, |ui| {
                            ui.horizontal(|ui| {
                                if ui
                                    .selectable_value(
                                        &mut self.config.mode,
                                        ProxyMode::StreamRepair,
                                        "Stream Repair",
                                    )
                                    .changed()
                                {
                                    config_changed = true;
                                }
                                if ui
                                    .selectable_value(
                                        &mut self.config.mode,
                                        ProxyMode::SyncToSse,
                                        "Sync -> SSE Emulation",
                                    )
                                    .changed()
                                {
                                    config_changed = true;
                                }
                            });
                        });
                        let mode_hint = match self.config.mode {
                            ProxyMode::StreamRepair => "stream:true + дописывание finish_reason",
                            ProxyMode::SyncToSse => "stream:false + эмуляция SSE",
                        };
                        ui.label(RichText::new(mode_hint).size(11.5).color(COLOR_MUTED));
                        ui.end_row();

                        // Row 5: Optional Override Reasoning Effort dropdown
                        ui.label(RichText::new("Override Reasoning Effort:").strong());
                        ui.add_enabled_ui(!running, |ui| {
                            egui::ComboBox::from_id_salt("reasoning_effort_combo")
                                .selected_text(self.config.reasoning_effort.label())
                                .width(170.0)
                                .show_ui(ui, |ui| {
                                    for option in ReasoningEffortOverride::ALL {
                                        if ui
                                            .selectable_value(
                                                &mut self.config.reasoning_effort,
                                                option,
                                                option.label(),
                                            )
                                            .changed()
                                        {
                                            config_changed = true;
                                        }
                                    }
                                });
                        });
                        let effort_hint = match self.config.reasoning_effort.as_api_value() {
                            None => "как прислал клиент".to_string(),
                            Some(val) => format!("reasoning_effort: \"{val}\""),
                        };
                        ui.label(RichText::new(effort_hint).size(11.5).color(COLOR_MUTED));
                        ui.end_row();
                    });

                // Optional hint when running.
                if running {
                    ui.add_space(2.0);
                    ui.label(
                        RichText::new(
                            "Для изменения параметров прокси или Mode / Reasoning Effort остановите прокси.",
                        )
                        .size(11.0)
                        .color(COLOR_MUTED),
                    );
                }

                // Error banner or transient toast message.
                if let Some(ref err) = self.status_error {
                    ui.add_space(4.0);
                    egui::Frame::default()
                        .fill(Color32::from_rgb(72, 28, 30))
                        .stroke(Stroke::new(1.0, COLOR_STOPPED))
                        .corner_radius(CornerRadius::same(4))
                        .inner_margin(Margin::symmetric(8, 5))
                        .show(ui, |ui| {
                            ui.label(RichText::new(err).color(Color32::from_rgb(255, 195, 195)));
                        });
                } else if let Some((ref msg, at)) = self.toast {
                    if at.elapsed() < Duration::from_secs(3) {
                        ui.add_space(2.0);
                        ui.label(RichText::new(msg).size(11.5).color(COLOR_RUNNING));
                        ctx.request_repaint_after(Duration::from_millis(250));
                    } else {
                        self.toast = None;
                    }
                }
            });

        if config_changed {
            self.save_config();
        }
    }

    fn draw_logger_panel(&mut self, ctx: &egui::Context) {
        let total_count = self.logs.len();
        let filtered_count = self
            .logs
            .iter()
            .filter(|e| self.status_filter == StatusFilter::All || e.is_error)
            .count();

        egui::SidePanel::left("logger_panel")
            .resizable(true)
            .default_width(500.0)
            .min_width(340.0)
            .frame(
                egui::Frame::default()
                    .fill(COLOR_PANEL_BG)
                    .inner_margin(Margin::symmetric(10, 10))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(42, 46, 56))),
            )
            .show(ctx, |ui| {
                // Toolbar row.
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Лог запросов").size(14.0).strong());
                    ui.label(
                        RichText::new(format!("({filtered_count} / {total_count})"))
                            .size(12.0)
                            .color(COLOR_MUTED),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.button("Очистить логи").clicked() {
                            self.logs.clear();
                            self.selected_id = None;
                        }
                    });
                });

                ui.add_space(4.0);

                // Filter selector row.
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Фильтр:").size(12.0).color(COLOR_MUTED));
                    ui.selectable_value(&mut self.status_filter, StatusFilter::All, "Все");
                    ui.selectable_value(
                        &mut self.status_filter,
                        StatusFilter::ErrorsOnly,
                        "Только ошибки",
                    );
                });

                ui.add_space(6.0);
                ui.separator();
                ui.add_space(4.0);

                if filtered_count == 0 {
                    ui.add_space(24.0);
                    ui.vertical_centered(|ui| {
                        let empty_msg = if total_count == 0 {
                            "Пока нет запросов.\nЗапустите прокси и направьте клиент на локальный URL."
                        } else {
                            "Нет запросов, соответствующих фильтру."
                        };
                        ui.label(RichText::new(empty_msg).color(COLOR_MUTED));
                    });
                    return;
                }

                let mut clicked_id: Option<u64> = None;

                ScrollArea::vertical()
                    .id_salt("request_logger_scroll")
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        for entry in &self.logs {
                            if self.status_filter == StatusFilter::ErrorsOnly && !entry.is_error {
                                continue;
                            }

                            let is_selected = self.selected_id == Some(entry.id);
                            let bg = if is_selected {
                                COLOR_ROW_SELECTED
                            } else {
                                COLOR_ROW_BG
                            };
                            let border = if is_selected {
                                Stroke::new(1.2, COLOR_STREAM_TAG)
                            } else {
                                Stroke::new(1.0, Color32::from_rgb(44, 48, 58))
                            };

                            let frame_resp = egui::Frame::default()
                                .fill(bg)
                                .stroke(border)
                                .corner_radius(CornerRadius::same(5))
                                .inner_margin(Margin::symmetric(9, 7))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());

                                    // Line 1: Kind tag + Method/Path + Status badge
                                    ui.horizontal(|ui| {
                                        let tag_color = match entry.kind {
                                            RequestKind::StreamToSync => COLOR_STREAM_TAG,
                                            RequestKind::StreamRepair => COLOR_REPAIR_TAG,
                                            RequestKind::StreamRepaired => COLOR_WARN,
                                            RequestKind::ReasoningAborted => COLOR_STOPPED,
                                            RequestKind::Passthrough => COLOR_PASS_TAG,
                                        };
                                        ui.label(
                                            RichText::new(entry.kind.tag())
                                                .monospace()
                                                .size(11.0)
                                                .strong()
                                                .color(tag_color),
                                        );

                                        let status_color = match entry.status_code {
                                            Some(200..=299) if !entry.is_error => COLOR_RUNNING,
                                            Some(400..=499) => COLOR_WARN,
                                            Some(500..=599) => COLOR_STOPPED,
                                            _ if entry.is_error => COLOR_STOPPED,
                                            _ => COLOR_MUTED,
                                        };

                                        ui.with_layout(
                                            egui::Layout::right_to_left(egui::Align::Center),
                                            |ui| {
                                                ui.label(
                                                    RichText::new(&entry.status_text)
                                                        .monospace()
                                                        .size(11.5)
                                                        .strong()
                                                        .color(status_color),
                                                );
                                            },
                                        );
                                    });

                                    // Line 2: HTTP Method + Path
                                    ui.label(
                                        RichText::new(format!("{} {}", entry.method, entry.path))
                                            .monospace()
                                            .size(12.0)
                                            .color(Color32::from_rgb(230, 235, 245)),
                                    );

                                    // Line 3: Metadata (time, model, latency, tokens)
                                    ui.horizontal_wrapped(|ui| {
                                        ui.label(
                                            RichText::new(&entry.timestamp)
                                                .monospace()
                                                .size(10.5)
                                                .color(COLOR_MUTED),
                                        );
                                        ui.label(RichText::new("|").size(10.5).color(COLOR_MUTED));
                                        let model_label = entry.model.as_deref().unwrap_or("—");
                                        ui.label(
                                            RichText::new(model_label)
                                                .monospace()
                                                .size(10.5)
                                                .color(Color32::from_rgb(210, 218, 232)),
                                        );
                                        ui.label(RichText::new("|").size(10.5).color(COLOR_MUTED));
                                        ui.label(
                                            RichText::new(format!("{} мс", entry.latency_ms))
                                                .monospace()
                                                .size(10.5)
                                                .color(COLOR_MUTED),
                                        );
                                        ui.label(RichText::new("|").size(10.5).color(COLOR_MUTED));
                                        ui.label(
                                            RichText::new(format!(
                                                "tok: {}",
                                                entry.usage.format_compact()
                                            ))
                                            .monospace()
                                            .size(10.5)
                                            .color(COLOR_MUTED),
                                        );
                                    });
                                });

                            let click_resp = ui.interact(
                                frame_resp.response.rect,
                                ui.make_persistent_id(("log_row", entry.id)),
                                egui::Sense::click(),
                            );
                            if click_resp.hovered() && !is_selected {
                                ui.painter().rect_stroke(
                                    frame_resp.response.rect,
                                    CornerRadius::same(5),
                                    Stroke::new(1.0, COLOR_MUTED),
                                    egui::StrokeKind::Inside,
                                );
                            }
                            if click_resp.clicked() {
                                clicked_id = Some(entry.id);
                            }

                            ui.add_space(4.0);
                        }
                    });

                if let Some(id) = clicked_id {
                    self.selected_id = Some(id);
                }
            });
    }

    fn draw_inspector_panel(&mut self, ctx: &egui::Context) {
        let selected_entry = self
            .selected_id
            .and_then(|id| self.logs.iter().find(|e| e.id == id))
            .cloned();

        egui::CentralPanel::default()
            .frame(
                egui::Frame::default()
                    .fill(COLOR_PANEL_BG)
                    .inner_margin(Margin::symmetric(12, 10)),
            )
            .show(ctx, |ui| {
                let Some(entry) = selected_entry else {
                    ui.vertical_centered(|ui| {
                        ui.add_space(ui.available_height() * 0.35);
                        ui.label(
                            RichText::new("Инспектор трафика")
                                .size(16.0)
                                .strong()
                                .color(Color32::from_rgb(200, 208, 220)),
                        );
                        ui.add_space(6.0);
                        ui.label(
                            RichText::new(
                                "Выберите любой запрос в списке слева для просмотра\nзаголовков, тел запросов/ответов и эмулированного SSE.",
                            )
                            .color(COLOR_MUTED),
                        );
                    });
                    return;
                };

                // Compact summary header.
                egui::Frame::default()
                    .fill(Color32::from_rgb(29, 32, 40))
                    .stroke(Stroke::new(1.0, Color32::from_rgb(46, 51, 64)))
                    .corner_radius(CornerRadius::same(5))
                    .inner_margin(Margin::symmetric(10, 7))
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.horizontal_wrapped(|ui| {
                            let tag_color = match entry.kind {
                                RequestKind::StreamToSync => COLOR_STREAM_TAG,
                                RequestKind::StreamRepair => COLOR_REPAIR_TAG,
                                RequestKind::StreamRepaired => COLOR_WARN,
                                RequestKind::ReasoningAborted => COLOR_STOPPED,
                                RequestKind::Passthrough => COLOR_PASS_TAG,
                            };
                            ui.label(
                                RichText::new(entry.kind.tag())
                                    .monospace()
                                    .strong()
                                    .color(tag_color),
                            );
                            ui.label(
                                RichText::new(format!("{} {}", entry.method, entry.target_url))
                                    .monospace()
                                    .color(Color32::from_rgb(230, 236, 246)),
                            );
                        });
                        ui.horizontal_wrapped(|ui| {
                            let status_color = if entry.is_error {
                                match entry.status_code {
                                    Some(400..=499) => COLOR_WARN,
                                    _ => COLOR_STOPPED,
                                }
                            } else {
                                COLOR_RUNNING
                            };
                            ui.label(
                                RichText::new(&entry.status_text)
                                    .monospace()
                                    .strong()
                                    .color(status_color),
                            );
                            ui.label(RichText::new("|").color(COLOR_MUTED));
                            ui.label(
                                RichText::new(format!("{} мс", entry.latency_ms))
                                    .monospace()
                                    .color(COLOR_MUTED),
                            );
                            ui.label(RichText::new("|").color(COLOR_MUTED));
                            ui.label(
                                RichText::new(format!(
                                    "Модель: {}",
                                    entry.model.as_deref().unwrap_or("—")
                                ))
                                .monospace()
                                .color(COLOR_MUTED),
                            );
                            ui.label(RichText::new("|").color(COLOR_MUTED));
                            ui.label(
                                RichText::new(format!("Токены: {}", entry.usage.format_compact()))
                                    .monospace()
                                    .color(COLOR_MUTED),
                            );
                        });
                    });

                ui.add_space(8.0);

                let sse_tab_label = match entry.kind {
                    RequestKind::StreamRepair
                    | RequestKind::StreamRepaired
                    | RequestKind::ReasoningAborted => "Output SSE",
                    RequestKind::StreamToSync | RequestKind::Passthrough => "Emulated SSE",
                };

                // Tab bar + Copy button.
                let mut copy_payload: Option<(&'static str, String)> = None;

                ui.horizontal(|ui| {
                    ui.selectable_value(
                        &mut self.inspector_tab,
                        InspectorTab::ClientRequest,
                        "Client Request",
                    );
                    ui.selectable_value(
                        &mut self.inspector_tab,
                        InspectorTab::UpstreamRequest,
                        "Upstream Request",
                    );
                    ui.selectable_value(
                        &mut self.inspector_tab,
                        InspectorTab::UpstreamResponse,
                        "Upstream Response",
                    );
                    ui.selectable_value(
                        &mut self.inspector_tab,
                        InspectorTab::EmulatedSse,
                        sse_tab_label,
                    );

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let (btn_label, text_to_copy) = match self.inspector_tab {
                            InspectorTab::ClientRequest => {
                                ("Копировать JSON", entry.client_request_body.clone())
                            }
                            InspectorTab::UpstreamRequest => {
                                ("Копировать JSON", entry.upstream_request_body.clone())
                            }
                            InspectorTab::UpstreamResponse => {
                                ("Копировать JSON", entry.upstream_response_body.clone())
                            }
                            InspectorTab::EmulatedSse => {
                                ("Копировать SSE", entry.emulated_sse.clone())
                            }
                        };
                        if ui.button(btn_label).clicked() {
                            copy_payload = Some((btn_label, text_to_copy));
                        }
                    });
                });

                if let Some((_label, text)) = copy_payload {
                    ctx.copy_text(text);
                    let tab_name = match self.inspector_tab {
                        InspectorTab::ClientRequest => "Client Request",
                        InspectorTab::UpstreamRequest => "Upstream Request",
                        InspectorTab::UpstreamResponse => "Upstream Response",
                        InspectorTab::EmulatedSse => sse_tab_label,
                    };
                    self.set_toast(format!("Содержимое вкладки «{tab_name}» скопировано"));
                }

                ui.separator();
                ui.add_space(4.0);

                // Tab contents.
                let (headers_title, headers_opt, body_title, body_text) = match self.inspector_tab {
                    InspectorTab::ClientRequest => (
                        "Заголовки клиента (секреты замаскированы)",
                        Some(entry.client_request_headers.as_str()),
                        "Тело запроса от клиента",
                        entry.client_request_body.as_str(),
                    ),
                    InspectorTab::UpstreamRequest => (
                        "Заголовки к апстриму (секреты замаскированы)",
                        Some(entry.upstream_request_headers.as_str()),
                        "Модифицированное тело запроса (ушло на Host URL)",
                        entry.upstream_request_body.as_str(),
                    ),
                    InspectorTab::UpstreamResponse => (
                        "Заголовки ответа апстрима",
                        Some(entry.upstream_response_headers.as_str()),
                        "Тело ответа от апстрима",
                        entry.upstream_response_body.as_str(),
                    ),
                    InspectorTab::EmulatedSse => (
                        "",
                        None,
                        "Итоговый SSE-поток (отдан клиенту)",
                        entry.emulated_sse.as_str(),
                    ),
                };

                ScrollArea::vertical()
                    .id_salt(("inspector_scroll", entry.id, self.inspector_tab as u8))
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if let Some(headers_text) = headers_opt {
                            egui::CollapsingHeader::new(RichText::new(headers_title).strong())
                                .id_salt(("headers_collapse", self.inspector_tab as u8))
                                .default_open(true)
                                .show(ui, |ui| {
                                    let mut ro = headers_text;
                                    ui.add(
                                        TextEdit::multiline(&mut ro)
                                            .font(egui::TextStyle::Monospace)
                                            .desired_width(f32::INFINITY)
                                            .desired_rows(4),
                                    );
                                });
                            ui.add_space(8.0);
                        }

                        ui.label(RichText::new(body_title).strong());
                        ui.add_space(4.0);

                        let display_body = if body_text.is_empty() {
                            "(пустое тело)"
                        } else {
                            body_text
                        };
                        let mut ro_body = display_body;
                        ui.add(
                            TextEdit::multiline(&mut ro_body)
                                .font(egui::TextStyle::Monospace)
                                .desired_width(f32::INFINITY)
                                .desired_rows(20),
                        );
                    });
            });
    }
}

impl eframe::App for ProxyApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        self.apply_theme(ctx);
        self.drain_logs();

        self.draw_top_controls(ctx);
        self.draw_logger_panel(ctx);
        self.draw_inspector_panel(ctx);
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        if let Some(mut handle) = self.proxy_handle.take() {
            handle.stop();
        }
        let _ = self.config.save();
    }
}
