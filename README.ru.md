# OpenKOR

*[English](README.md) | Русский*

**OpenKOR** — открытая реализация движка **Hard Truck 2: King of the Road** (*«Дальнобойщики 2»*, `v8.0 30.01.03`), написанная **на 100% чистом Rust** (`#![forbid(unsafe_code)]`, Edition 2024).

Проект заменяет оригинальный 32-битный Windows-стек (Direct3D 7, DirectSound, DirectInput, DirectPlay) на переносимый 64-битный Rust-стек (`wgpu`, `winit`, `cpal`, `symphonia`, `gilrs` и чистую Rust-реализацию UDP-протокола, совместимого с ENet), сохраняя бинарную совместимость с ресурсами, сохранениями `.pl1` и записями `.tr` оригинальной игры.

> **Важно — проект не содержит ресурсов оригинальной игры**
>
> Репозиторий OpenKOR **не включает** защищённые авторским правом файлы, бинарники, текстуры, модели, звуки, видеоролики, `TRUCK.INI` или сохранения `DRIVER.pl1` из игры *«Дальнобойщики 2» / Hard Truck 2: King of the Road*. Для запуска требуется легально приобретённая копия оригинальной игры: укажите путь к её папке через `--game-dir` (или импортируйте папку / `.zip` на стартовом экране Android).
>
> *Hard Truck 2: King of the Road* и *«Дальнобойщики 2»* являются товарными знаками их правообладателей. OpenKOR — независимый некоммерческий проект сообщества, не связанный с SoftLab-NSK, 1C или JoWooD.

---

## Основные возможности

- **100% чистый Rust**: 18 модульных крейтов `crates/openkor-*`; 17 строго под `#![forbid(unsafe_code)]` и тонкая точка входа `openkor-android` (`cdylib`) под `#![deny(unsafe_code)]` (ноль `unsafe`-блоков/функций, ноль `extern "C"`).
- **Современная графика (`wgpu` + WGSL)**: бэкенды Metal, Vulkan и DirectX 12 (без устаревшего GLES); единый пайплайн **Clustered Forward+ HDR** со встроенным пресетом **Classic**, Reversed-Z буфером глубины, динамическими тенями (CSM солнца/луны + атлас теней фар и фонарей), динамическим кубическим `EnvProbe`, мокрым асфальтом/лужами и Desktop Half/Full-Res SSR, HDR Bloom, Desktop GTAO, MSAA (`1×`/`2×`/`4×`) и 3D-FXAA, HiDPI авто-масштабом рендера, GPU instancing, атмосферным туманом, широкоформатным обзором Hor+ и фиксированной 60 Гц симуляцией с полной `120–240+ Гц` интерполяцией.
- **Моддинг и PBR-оверлеи**: многослойные каталоги модов `--mod-dir` поверх VFS со слиянием правил `materials.ini` и автоподхватом PBR-карт (`*_normal.png`, `*_roughness.png`, `*_metallic.png`, `*_emissive.png`) рядом с оригинальными `.txr`/`.res`.
- **Звук и видео**: воспроизведение аудио на чистом Rust (`cpal` + `symphonia`) и встроенные Rust-декодеры видеороликов `.avi`/`.bne` (Cinepak / Indeo 5).
- **Совместимость с оригиналом**: регистронезависимая виртуальная ФС (`openkor-vfs`) для Linux `ext4` и Android scoped storage, граница CP1251 ↔ UTF-8, бинарно-совместимая работа с `.b3d`, `.res`, `.txr`, `.msk`, `.pl1`, `.tr` и `TRUCK.INI` (настройки OpenKOR хранятся отдельно в `openkor.ini`).
- **Сетевая игра**: чистая Rust-реализация транспорта ENet 1.3.18 поверх UDP и LAN-обнаружения (`openkor-net`) вместо устаревшего DirectPlay 4A.
- **Улучшения и исправления**: задокументированы в [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md) (современный рендер, широкоформатный интерфейс, сглаженная карта, разблокированный FPS, исправления ABS/КПП/трафика, PNG-скриншоты, сетевой режим).

---

## Статус платформ

| Платформа | Архитектура | Графика / Звук / Ввод | Статус |
|---|---|---|---|
| **macOS** | `ARM64` / `x64` | `wgpu` (Metal) / `cpal` / `winit` + `gilrs` | Работает (основная платформа разработки на Apple Silicon) |
| **Windows** | `x64` / `ARM64` | `wgpu` (DX12 / Vulkan) / `cpal` / `winit` + `gilrs` | Поддерживается (сборка из исходников) |
| **Linux** | `x64` / `ARM64` | `wgpu` (Vulkan) / `cpal` / `winit` + `gilrs` | Поддерживается (регистронезависимый VFS для `ext4`) |
| **Android** | `ARM64` (`arm64-v8a`) | `GameActivity` + `wgpu` (Vulkan) / `cpal` (AAudio) | Работает (импорт `.zip`/папки через SAF в `android/`) |

---

## Требования

- **Rust**: ветка `stable` (MSRV **1.89**, Edition **2024**, закреплён в `rust-toolchain.toml`) с компонентами `rustfmt` и `clippy`.
- **Python 3.11+**: опционально для `tools/rust_audit.py` и `tools/run_scenarios.py` (только стандартная библиотека).
- **Android (опционально)**: Android SDK / NDK, JDK 21 и [`cargo-ndk`](https://github.com/bbqsrc/cargo-ndk).
- **Файлы оригинальной игры**: каталог с `TRUCK.INI`, `COMMON/`, `ENV/` и т. д. от *«Дальнобойщики 2»* (`v8.0`).

---

## Сборка и запуск

### Десктоп (macOS / Linux / Windows)

```bash
# Сборка интерактивного и headless-бинарников в release
cargo build --release -p openkor-app --bin openkor --bin openkor-headless

# Запуск игры с указанием папки с оригинальными ресурсами
cargo run --release -p openkor-app --bin openkor -- --game-dir /path/to/king_of_the_road
```

Полезные флаги запуска (пресеты и параметры графики также доступны в игре в меню **Настройки → Графика** и сохраняются в `openkor.ini`):
- `--game-dir <path>` — путь к папке с файлами игры (автопоиск: `$OPENKOR_GAME_DIR`, `.`, папка с исполняемым файлом или `OpenKOR.app`, иначе `../game`)
- `--mod-dir <path>` — подключение read-only каталогов с модами поверх базовых файлов (можно указывать несколько раз; поддерживает слияние `materials.ini` и PBR-карты PNG)
- `--msaa <1|2|4>`, `--render-scale <0.50..1.50>`, `--no-lod` / `--lod` — мультисемплинг MSAA, внутренний масштаб 3D-рендера и управление LOD
- `--shadows <off|low|medium|high|ultra>`, `--reflections <off|low|medium|high|ultra>` — качество динамических теней (CSM + фары/фонари) и отражений (EnvProbe + мокрый асфальт/SSR)
- `--bloom <on|off>`, `--ao <on|off>`, `--fxaa <on|off>` — управление HDR Bloom, Desktop GTAO и 1× 3D FXAA
- `--vsync` / `--no-vsync`, `--max-fps <N>`, `--no-interp`, `--lockstep` — управление кадровой частотой и интерполяцией
- `--fullscreen` / `--windowed`, `--width <W> --height <H>` — параметры окна
- `--no-movies`, `--no-music`, `--silent-audio` — отключение роликов и звука

### macOS (бандл `.app`)

```bash
# Собрать и упаковать target/macos/OpenKOR.app с Retina-иконкой и ad-hoc подписью
python3 tools/package_macos_app.py
```

Положите `OpenKOR.app` прямо в папку с оригинальной игрой (рядом с `TRUCK.INI` и `COMMON/`) и запускайте двойным кликом в Finder, либо передайте путь явно: `open target/macos/OpenKOR.app --args --game-dir /path/to/king_of_the_road`. Если Gatekeeper блокирует скачанный из браузера релиз без платной подписи Apple Developer, снимите карантин командой `xattr -cr OpenKOR.app` (или разрешите запуск в *Системные настройки → Конфиденциальность и безопасность*).

### Android (`arm64-v8a`)

```bash
rustup target add aarch64-linux-android
cd android && ./gradlew :app:assembleDebug
```

При первом запуске экран `SetupActivity` предложит выбрать `.zip`-архив или папку с файлами оригинальной игры и один раз скопирует их во внутреннее хранилище приложения. Подпись `release`-сборки настраивается через свойства Gradle (`openkor.keystoreFile`, `openkor.keystorePassword`, `openkor.keyAlias`, `openkor.keyPassword`) или переменные окружения `OPENKOR_KEYSTORE_*` / `OPENKOR_KEY_*`.

### Проверки и сценарии

```bash
# Форматирование, clippy, тесты и аудит безопасности/слоёв
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
python3 tools/rust_audit.py

# Опционально: прогон декларативных сценариев на локальной копии игры
python3 tools/run_scenarios.py --game-dir /path/to/king_of_the_road
```

---

## Документация

- [`docs/ROADMAP.md`](docs/ROADMAP.md) — дорожная карта развития графики и рендера (Clustered Forward+, динамические тени, освещение, отражения и моддинг)
- [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md) — задокументированные улучшения и исправления относительно оригинала `v8.0`
- [`docs/SMOKE_TEST.md`](docs/SMOKE_TEST.md) — чек-лист ручной и кроссплатформенной проверки
- [`docs/mechanics/`](docs/mechanics/) — справочники игровых механик (физика, AI и экономика, погода и небо, эффекты, звук, динамические объекты, рендер/UI, мультиплеер)
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — руководство для контрибьюторов

---

## Благодарности

- Благодарность автору проекта **`ht2-rev`**, чья чистая Rust-реализация легла в основу OpenKOR.
- Благодарность авторам и сообществу проекта **King of the Road: Enhanced** (`king_enhanced`) за открытые знания об устройстве подсистем игры, каталог оригинальных багов и протокол сетевой игры ENet, с которым совместим OpenKOR.
- Благодарность оригинальной команде SoftLab-NSK за создание игры *«Дальнобойщики 2»*.

## Лицензия

OpenKOR распространяется под лицензией [MIT](LICENSE).
