# OpenCode NoStream Proxy

Десктопный GUI HTTP-прокси на Rust (`eframe`/`egui` + `axum` + `reqwest`) для OpenAI-совместимых API.

Помогает работать с upstream-провайдерами, у которых потоковые (`stream: true`) ответы на `chat/completions` работают нестабильно, обрываются без `finish_reason`/`[DONE]` или зависают.

## Режимы работы

- **`SyncToSse`** (по умолчанию) — перехватывает запросы с `stream: true`, отправляет их на upstream как не-потоковые (`stream: false`) и эмулирует SSE-ответ для клиента.
- **`StreamRepair`** — проксирует SSE-чанки от upstream в реальном времени и при обрыве/EOF достраивает недостающие `finish_reason` и `[DONE]`.

Остальные эндпоинты проксируются в режиме `passthrough`.

## Возможности

- Графический интерфейс на `eframe`/`egui` (1280×800) с сохранением настроек в JSON.
- Переопределение поля `reasoning_effort` в исходящих запросах (`Off`, `low`, `medium`, `high`, `max`).
- Журнал запросов с фильтрацией (`All` / `ErrorsOnly`), отображением модели, статуса, задержки, токенов (`prompt / completion`) и типа обработки (`[STREAM->SYNC]`, `[STREAM REPAIR]`, `[STREAM REPAIRED]`, `[REASONING ABORTED]`, `[PASSTHROUGH]`).
- Инспектор трафика с вкладками:
  - `ClientRequest`
  - `UpstreamRequest`
  - `UpstreamResponse`
  - `EmulatedSse`
- Автоматическое маскирование чувствительных заголовков (`Authorization`, `Proxy-Authorization`, `X-API-Key`, `API-Key`, `Cookie`, `Set-Cookie`) в UI.
- Хранение конфигурации в стандартной директории конфигов ОС (`com.opencode.nostream-proxy/config.json`) с резервным сохранением рядом с бинарником.

## Структура проекта

```text
src/
├── main.rs    # Точка входа, инициализация Tokio runtime и окна eframe
├── models.rs  # Конфигурация (AppConfig), режимы прокси, модели логов и утилиты
├── proxy.rs   # HTTP-сервер на axum, проксирование, эмуляция и восстановление SSE
└── ui.rs      # Десктопный интерфейс на egui
```

## Сборка и запуск

Требуется установленный [Rust](https://www.rust-lang.org/) (edition 2021).

```bash
# Запуск в режиме разработки
cargo run

# Сборка релизного бинарника
cargo build --release
```

На Windows релизная сборка компилируется без консольного окна (`windows_subsystem = "windows"`).

## Настройка и подключение клиента

1. Запустите приложение и задайте параметры:
   - **Host URL** — адрес upstream OpenAI-совместимого API (по умолчанию `https://api.openai.com/v1`).
   - **API Key** — ключ доступа (если требуется).
   - **Listen Addr** — локальный адрес прослушивания (по умолчанию `127.0.0.1:8787`).
   - **Mode** — режим обработки потоковых запросов (`SyncToSse` или `StreamRepair`).
   - **Reasoning Effort** — принудительное значение `reasoning_effort` (или `Off (as client)`).
2. Запустите прокси и укажите в вашем клиенте (например, OpenCode) базовый URL:
   ```text
   http://127.0.0.1:8787/v1
   ```
   (Если указать `0.0.0.0:<port>`, клиентский URL отобразится как `http://127.0.0.1:<port>/v1`.)

## Конфигурация

Файл `config.json` сохраняется автоматически с полями:

```json
{
  "host_url": "https://api.openai.com/v1",
  "api_key": "",
  "listen_addr": "127.0.0.1:8787",
  "mode": "SyncToSse",
  "reasoning_effort": "Off"
}
```
