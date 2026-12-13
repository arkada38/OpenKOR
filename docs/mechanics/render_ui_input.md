# Рендер, интерфейс и ввод — retail `v8.0` vs `OpenKOR`

Технический справочник конвейера рендеринга, 2D-интерфейса и платформенного ввода **Hard Truck 2: King of the Road** («Дальнобойщики 2», `v 8.0 30.01.03`), сверенный по `crates/openkor-scene`, `crates/openkor-render`, `crates/openkor-ui`, `crates/openkor-app` и эталонным `src/engine/`, `src/truck/`.

> **Статус в `OpenKOR`:** все три подсистемы полностью реализованы на pure-Rust (`#![forbid(unsafe_code)]`, `wgpu 31` + WGSL, `winit` + `gilrs`) и работают в `openkor` без участия C++/FFI. Инвариантность оракула гарантируется безусловным откатом временных мутаций `SceneGraph` в конце `LiveWorldRenderer::render` (`crates/openkor-app/src/live_game.rs:7429-7433`).

---

## 1. Конвейер 3D-рендера (`openkor-scene` → `openkor-render` → `openkor-app`)

### 1.1. Слои, координаты, камеры и широкоформатный режим (Hor+)
- **Трёхслойная архитектура**:
  1. `openkor-scene` (headless): `SceneGraph` (`graph.rs`), портально-кластерный обход видимости и LOD (`collect_visible` / `collect_visible_interpolated`, `visibility.rs:946-1019`), компилятор 2-стадийных материалов (`compile_material_state`, `material.rs:255-590`), отбор света и туман (`lighting.rs`), сборка батчей (`compile_scene_draws*`, `draw_compile.rs:487-600`).
  2. `openkor-render` (`wgpu 31` + WGSL; Metal через `objc2-metal`, Vulkan, DX12, GLES): `RenderEngine` (`engine.rs`) с внеэкранным буфером нативного разрешения `scene_color` (`Rgba8Unorm`) + `scene_depth` (`Depth24Plus`), универсальным шейдером `SCENE_WGSL` (`shaders.rs:388-815`, вершина `76 B`, `DrawUniforms` `1424 B`), пробросом `OwnedDisplayHandle` в `InstanceDescriptor` без удержания `Arc<Window>`, единым `acquire_surface_frame` (`CurrentSurfaceTexture` + `Queue::present` с реконфигурацией после `Suboptimal`), `SceneAssetBank` (`formats_upload.rs`), `SceneSubmitter` (`scene_submit.rs`) и эмиттерами мира (`world_emitters.rs`).
  3. `openkor-app`: `LiveWorldRenderer::render` (`live_game.rs:4758-7437`) оркестрирует все проходы кадра.
- **Координаты и глубина**: мир в **Z-up** (`+X` вправо, `+Y` вперёд, `+Z` вверх). `build_d3d_camera_matrices` (`lighting.rs:218-243`) переводит его в **левостороннее пространство D3D7** (`RotX(-π/2) * Scale(1, 1, -1)`, константа `0xbfc9_0fda`). Проекция (`visibility.rs:280-351`) формирует нативную глубину **`[0, 1]`**, напрямую совместимую с `wgpu`. Выходящие за край экрана вьюпорты (боковые зеркала) обрезаются через `clamp_pixel_viewport` + `vp_remap` (`openkor-render/src/math.rs:88-142`).
- **Режимы камеры**:
  - **Кабина** (`camera_mode_1400 == 0`): внешняя модель тягача игрока скрывается, в Pass 5.5 рисуется 3D-кабина `COMMON/CABINES.B3D`; взгляд влево/вправо сглаживается (`slew_cab_look_yaw`, `live_game.rs:4779-4789`).
  - **Внешняя (`ChaseCamera`)** (`openkor-scene/src/camera.rs:1069-1210`): 1:1 порт `WobChase` с выталкиванием лучами от стен (`cam_avoid_objects_with`); в Pass 5.6 рисуется 3D мини-панель (`Panel`/`PanelSpace`).
  - **ТВ / Демо / Реплей (`TvCamera`)** (`camera.rs:543-623`): все 6 оригинальных режимов (`FixedRear=0`, `CarFollow=1`, `Circle=2`, `RoadAbove=3`, `RoadLow=4`, `Trackside=5`) и цикл `[2, 4, 1, 0, 3, 1]` с таймаутами `7 / ∞ / 15 / 10 с`.
  - **Свободная камера**: `FreeCamState` (`Shift+F2` в `openkor`, а также `openkor_viewer`).
- **Hor+ Widescreen и FOV**: `compute_pyramid_fov` (`camera.rs:77-96`) даёт `xpyramid = 1.6` в кабине (`1.2..=2.0` клавишами `Home`/`End`) и `2.0` снаружи. При `aspect > 1.34` `proj.m[0]` масштабируется на `(4.0 / 3.0) / aspect` (`lighting.rs:224-230`, паритет `src/engine/renderer.cpp:3399-3404`). Зеркала передают `native_aspect = None`.
- **Зеркала заднего вида (НЕ RTT)**: рисуются напрямую в `scene_color`/`scene_depth` внутри scissored sub-viewport (`render_mirror_subview`, `live_game.rs:4390-4570`; `build_mirror_camera`, `scene_submit.rs:70-100`) с поворотом `RotZ(π)`, инвертированным `proj.m[0]` и `mirror_parity = true` (переворот culling `CW ↔ CCW`), `near_z = 0.20`, `far_z = max(fog_end, 450.0)`.
  - Боковые зеркала (`m16\mirrL{L,H}.msk`, `mirrR{L,H}.msk`) рисуются в **Pass 5.25** *до* 3D-кабины, чтобы стойки кабины естественно перекрывали края; на широких экранах оба зеркала могут отображаться одновременно.
  - Верхнее зеркало (`m16\mirrTL.msk` `300×100` при `<900p`, `mirrTH.msk` `480×170` при `>=900p`) рисуется в **Pass 6** *после* кабины при `show_mirror && |cab_look_yaw| < 0.15`.

### 1.2. Порядок проходов кадра и сортировка батчей
Внутри `SceneSubmitter::submit_compiled_frame` (`scene_submit.rs:153-277`) скомпилированные батчи делятся на 3 прохода:
- **Pass 0 (Z-buffered opaque)**: непрозрачная геометрия и асфальт (`mat_road*` вместе со Stage-1 `mat_refl_road` удерживаются в Pass 0, чтобы дорога писала глубину первой).
- **Pass 1 (Z-buffered translucent)**: полупрозрачные батчи с `z_write = false` (кроме сплошных `Argb4444`-фасадов вроде `mat_store_h2`, где все альфа-нибблы `>= 8`). Особая ветка для **`$$People`** (`scene_submit.rs:194-229, 1091-1114`): Z-сортировка от дальнего к ближнему + сохранённый `z_write_enable` + `alpha_test = GREATER 15` (1:1 с `renderer.cpp:2421-2423`).
- **Pass 2 (Non-Z painter's order)**: небо (`gr_main`), 3D-кабина (`*Cab`), оверлеи `noz*`.
- **Портальный scissor**: обычные комнатные порталы отсекаются на CPU без GPU-scissor (исключает вертикальные щели стен); GPU-scissor включается только для планарных зеркал (`mirror_parity != root_view.mirror_parity`).

Полная последовательность кадра в `LiveWorldRenderer::render` (`live_game.rs:5553-7426`):

| Проход | Содержимое и ключевые детали |
|---|---|
| **Clear** | `COLOR_AND_DEPTH` цветом `weather_out.sky_clear_color`. |
| **Pass 0.5** | `BACKFILES` горизонтальный фон (если нет `sky_root`): полосы верха/низа + циклический горизонт (`compute_backdrop_strips`). |
| **Pass 1** | Небесный купол (`render_sky_pass_with_parallax`): Z-параллакс `SkyDomeSpace`, `far_z = 30000`, без тумана, обратный порядок батчей (`sky_tex → sun/moon → clouds → fon_main`), затем очистка **только глубины**. |
| **Pass 2** | Сбор внешних источников света: солнце/луна, `FaderList` `"ThrowLamp"` (`<= 240 м`), вспышки, огонь АЗС, фары машин (`build_world_headlights`), проблесковые маячки полиции. |
| **Pass 3** | Молнии шторма (`render_lightning_bolt_world`). |
| **Pass 4a** | Обход видимости комнат, `Faza8Key` (`8 Гц`), `$$WeldingSparkles`. |
| **Pass 4b** | Террейн Алмазного (`TerrainRenderer`, `ENV/terrain0..2.raw`, статическая сетка `192×192`, шаг `15.625 м`, разрез по высоте `459.4 м` на `ter000`/`ter100` + процедурные кусты/деревья) — рисуется **до** комнат, чтобы озёра `mat_water` в `room_aa_000` ложились поверх земли. |
| **Pass 4c** | Потоковые B3D-комнаты (`compile_scene_draws_with_tree_sway`): процедурные `$$TreeGenerator1` с ветром и пружинным качанием `Sign_Swing`, подсветка `clamp(sky + 0.5*(sun + amb))`. |
| **Pass 4d** | Прибрежное море (`MarineRenderer`, модули `bd/be/bf/bg`, вырез суши `x <= -1700 && y <= 3750`): юбка `mat_horizon`, сетка волн `64×56` (`mat_sea0` + Stage-1 `mat_refl_water`, амплитуда `0.30..1.50 м`) и пена `PointList`. |
| **Pass 4.5** | Падающие физические деревья (`MoverKind::FallingTree`). |
| **Pass 5** | Машины + адаптивные тени на рельефе (`build_object_decal`, `4..16 × 6` с `effect_Shadow`) + блики фар/стопов/сирен (**Слой 2**: `kind = 0` и `kind = 1`). |
| **Pass 5.1** | **3-слойные фары** (аппаратные споты в Pass 2: `1` ближний `95 м`, `2` дальних `120 м`; **Слой 1**: обрезаемые по стенам лучи на дороге `Fx_Beam` `15.5 / 26.0 м`; **Слой 3**: объёмные конусы `VehGlowTable` `mat_l_noiseHEAD/STOP/RVRS`), тени `ParkedCar`/`TrashBox` (**5.1b**) и тени деревьев `shadtree0/1` в радиусе `160 м` (**5.1c**). |
| **Pass 5.2** | Осадки (`CRain`, `CSnow`, дорожные/водные `CDrops`) и ветровые частицы (`leave01..04`, `dust02`). |
| **Pass 5.25** | **5.25a** FX-оверлей: искры/трассеры, взрывы мин/пыль пуль (`bulletDust`/`mineExplose`), следы шин `trace0/1` (кольцо `4096`, `Trail_Follow`), горящие обломки `crPart1..4`, брызги, частицы транспорта (`1536` слотов, FIFO пыли колёс `512` с `20 Hz`-нормализацией и гейтом `Fx_TruckStill`, огонь капота `burn01..03`). **5.25b** Боковые зеркала кабины. |
| **Pass 5.5** | 3D-кабина `CABINES.B3D` (`near_z = 0.05, far_z = 50`, очистка глубины, без тумана, `quality_level = sub_model`) + капли на лобовом стекле (`glass_1/2.msk`). |
| **Pass 5.6** | Внешняя 3D мини-панель (`Panel`/`PanelSpace` в chase-камере). |
| **Pass 6** | Верхнее зеркало заднего вида (`mirrTL/TH.msk`). |
| **UI Pass** | 2D-интерфейс (`openkor-ui` → `UiRenderer`). |

### 1.3. Освещение, туман, мокрый асфальт и кабина
- **Лимит 8 источников света**: `MAX_SHADER_LIGHTS = 8` (`lighting.rs:16`), радиус точечных/спотов `4.0 / safe_sqrt(att2)`. Отбор кандидатов (`<= 255`) — 1:1 порт `Lights_Choose` (`choose_top_lights`, `lighting.rs:169-213`): базовый вес (`Directional 115 + (1 - d/far)*75`, `Spot 5`, `Point 0`) + яркость `10 * (0.30R + 0.59G + 0.11B)` + приоритет фейдера.
- **Туман**: вершинный линейный туман (`D3DFOG_LINEAR`, `eye_dist = |view_pos.z|`), цвет берётся из общего слота палитры `8` (синхронизирован с небом и вспышкой молнии `[235, 235, 255]`).
- **Отражения мокрой дороги (`mat_refl_road`, `0x2000`) и `road_materials[0..6]`**: `WeatherVisuals::apply_live` (`world_emitters.rs:1442-1453`) пишет серый свет дня в слот палитры `4` (применяется к `mat_road`, `mat_road0..mat_road4`), а `mat_refl_road` выставляет `flags |= 0x2000` и `reflect = clamp(stillness * 0.2, 0.0, 0.2)` (в сухую погоду `0.0`, в дождь до `0.2`, смешивание `BlendFactorAlpha`). Для планарных отражений `(flags & 0x2800) == 0x2800` `fs_main` считает UV1 попиксельно (`shaders.rs:780-789`), устраняя искажения на длинных полигонах дороги.
- **Освещение кабины, приборы и капли**:
  - Амбиент кабины: `sin(hour * π / 24)² * 0.5 + 0.5` (`0.5` ночью..`1.0` днём) + солнечный directional light, повёрнутый в локальные координаты тягача.
  - 3D-приборы (`Car_SetGauges`, `live_game.rs:5424-5468`): руль `{prefix}RuleSpace`, стрелки `TachoSpace`/`SpeedSpace`/`FuelArrowSpace`, 10 переключателей панели (`GearKey`, инвертированный `AvtoKey`, `ParkKey`, `FuelLampKey`, `TrailerKey`, `KMeter4..0Key`) + `DamageFCKey`, `RD_Key`, `RD_LampKey`, `GlassKey`, `Wiper[1|2]Space`.
  - Капли дождя (`WindscreenRainState`, `live_game.rs`): декодирует `5×5` ARGB4444 `txr\glass_1/2.msk` из `CABINES.RES`, штампует в `256×256` буфер `txr\glass.txr` (потолок альфы `144/255`), а преломление сцены в `txr\glass_env.txr` выполняется на GPU через `capture_glass_refraction` в `BLIT_WGSL` без CPU-readback.

### 1.4. Текстуры, мипмапы, 16× анизотропия и битовые флаги материалов
- **Загрузка и сглаживание краёв (`formats_upload.rs`, `pixels.rs`, `openkor-formats/src/txr.rs`)**: поддерживаются `.txr`/`.tga` (`Rgb565`, `Rgb555`, `Argb4444`, `Argb1555`, `Index8`, `Xrgb8888`, `Argb8888`, `Rgba8`), RLE `.msk`, `.plm` (наследуется от `COMMON.RES`), `.fon`/`.sft`. Все color-key и альфа-текстуры проходят 2-проходную дилатацию RGB в прозрачные пиксели (`dilate_transparent_edges_rgba8`) для исключения тёмных ореолов при фильтрации; color-key 3D-материалы получают `alpha_test > 0.5`.
- **Мипмапы и 16× анизотропная фильтрация**:
  - Одноуровневые непрозрачные `.txr` (`!color_key && !has_alpha_channel && w >= 4 && h >= 4`) автоматически получают полную 2×2 цепочку мипмапов (`generate_rgba8_mipmaps`); на `.msk`, шрифтах, фонах, `glass.txr`, cutout и `Argb4444` мипмапы подавлены.
  - `SamplerKey::new` (`openkor-render/src/math.rs:448-471`) + `RenderEngine::draw_3d` (`engine.rs:1753`) автоматически включают **16× анизотропную фильтрацию** (`anisotropy_clamp = 16`) на всех аппаратных GPU (и `1×` на программном рендерере/2D). В `scene_submit.rs:885-903` `auto_mip` принудительно активирует трилинейную фильтрацию + 16× AF на дорожных текстурах, у которых в заголовке `.txr` указан 1 уровень.
- **Основные флаги материалов (`openkor-formats/src/scene_res.rs:523-645`, `openkor-scene/src/material.rs:317-619`)**:
  `tex` (`0x1`), `ttx` (`0x3` с color-key `0x2`), `itx` (`0x41`), `move` (`0x4`), `rot` (`0x8`), `msk` (`0x10`), `transp` (`0x20`), `noz` (`0x80`), `nof` (`0x100`), `notile` (`0x200`), `att` (`0x400`), `env`/`env0..3` (`0x800`), `usecol` (`0x1000`), `reflect` (`0x2000`), `alphamirr` (`0x4000`), `notileu`/`notilev` (`0x8000`/`0x1_0000`), `nozw` (`0x4_0000`), `bumpcoord` (`0x8_0000`), `wave` (`0x10_0000`).

### 1.5. Гейты качества `Effects_FromSettings` и готовность к интерполяции Stage 5
- **`EffectsQualityTable::from_settings(grf, dtl)`** (`world_emitters.rs:5360-5447`, 23 флага/масштаба, 1:1 с `effects.cpp:6225-6252`, `a = grf/100, b = dtl/100`):
  - `a > 0, b > 0`: `wheel_dust`, `basic_fx`, `road_headlight_beams`.
  - `a > 0, b > 0.2`: `car_shadows`, `decals`.
  - `a > 0.2, b > 0.2`: `vapor_smoke`.
  - `a > 0.2, b > 0.5`: `glare_ext`, `weather_fx_ext`.
  - `a > 0.2, b > 0.8`: `volumetric_cones`, `volumetric_cones_hi`, `wind_debris`, `wind_leaves`.
  - `a > 0.5, b > 0.2`: `skidmarks`.
  - `a > 0.5, b > 0.5`: `road_drops`, `water_drops`, `reflections`, `max_fx`.
- **Интерполяция поз (`collect_visible_interpolated`)**: функция реализована и покрыта unit-тестами в `openkor-scene/src/visibility.rs:956-1019`, но в `LiveWorldRenderer::render` параметр `_alpha` пока не используется (передаётся `1.0`) — подключение интерполяции узлов, машин и камеры запланировано на **Stage 5** для разлочки FPS выше 60 Гц.

---

## 2. Интерфейс (`openkor-ui` → `UiRenderer`)

### 2.1. Ресурсные банки, локализация и шрифты
- **Headless-модель**: `crates/openkor-ui` генерирует детерминированный `UiDrawList` (`draw_list.rs:320-409`), который `UiRenderer` (`crates/openkor-render/src/ui_renderer.rs`) переводит в GPU-батч `draw_2d_quads_scissored`.
- **Три ресурсных пака (`UiPackId`)**: `LOAD.RES` (главное меню и попапы), `COMMON/ind16.RES` (экран загрузки и игровые курсоры/подсказки), `COMMON/esc16.RES` (HUD, зеркала, карта, F1–F5, ESC, АЗС/СТО, финал) + базовая палитра `COMMON/COMMON.RES`. Текстуры загружаются лениво при первом обращении.
- **Локализация (`MessTable`, `mess.rs:25-156`)**: разбирает `mess.txt` через `Vfs` (310 строк `0..309`, восьмеричные `\NNN` → CP1251 + UTF-8).
- **Шрифты (`ALL_RETAIL_FONTS`, `ui_renderer.rs:29-39`)**: все 9 оригинальных растровых шрифтов (`MENU.SFT`, `D1.SFT`, `MENU.FON`, `LARGE.FON`, `menublk.fon`, `icon.fon`, `matrix.fon`, `matrix1.fon`, `matrix2.fon`) с точными метриками `Font_TextWidth`/`Font_DrawText` (`pre_offsets`, `(adv - 1)`, `TextBaseline::Bottom`, сохранение нативного цвета `.fon`). Спецсмещения `icon.fon`: **`+128`** для LCD-счётчиков АЗС и **`+16`** для верхней панели. Для `dev_menu` встроен точный CP1251-атлас `8×16` (`DEV_MENU_FONT_8X16`).

### 2.2. Координатные пространства, якорение и `GrabbedBackdrop`
- **Логические холсты (`LogicalCanvas`, `draw_list.rs:235-316`)**:
  - Главное меню (`LOAD.RES`): `800×600` (4:3 letterbox).
  - Экран загрузки (`ind16.RES`): `1600×1200` (4:3 letterbox).
  - Внутриигровой HUD / ESC / экономика / `dev_menu`: `full_viewport(w, h)` (Hor+).
  - Флаги `TRUCK.INI [EFFECTS] video`: `16` (`640×480`), `32` (`800×600`), `48` (`1024×768`), `64` (`1280×1024`), пишутся как `274/290/306/322`.
- **Правила масштабирования и якорения**:
  - **Боковые панели ESC (`215×1200`) и экономики (`BackGas`, `BackService`, `BackMy`, `BackF5*`)**: `s = clamp(vh / 768.0, 0.4, 3.0)`, `ox = 0`, `oy = -216 * s`; ESC отсекается строго ниже верхней панели (`set_scissor`).
  - **Высокие панели HUD (`BackF1..F3.txr` слева, `CopterPanel` справа)**: `s = vh / 768.0`, `oy = -266 * s` (`g_cpY = -266` при 768p).
  - **Верхняя панель (`m16\tablo.txr`)**: срез `[479, 0, 1024, 50]`, центрируется сверху, дискретный масштаб `1.0` (`<1200p`), `4/3` (`1200..1800p`), `2.0` (`>=1800p`), ограничен `vw / 1024.0`.
  - **Карта / миникарта (`draw_retail_map`, `hud.rs:2553-2812`)**: при `aspect > 1.34` сжимается по X на `(4/3)/aspect` относительно левого якоря **`x = W / 20`** (`game_shell.cpp:513, 10514`).
  - **Финальные фоны `1600×1200` (`BackWin`/`BackLoose*`)**: центрируются с `s = clamp(vh / 768.0, 0.4, 3.0)`, верхняя панель скрыта.
- **Заморозка мира (`GrabbedBackdrop`)**: `freezes_world_with_backdrop()` (`controller.rs:126-133`) истинен для ESC-экранов, одиночных `F1–F3`, `F4` Биржи, `F5` рации и `EndGame` (снимок 3D-кадра через `engine.snapshot_scene()`, поверх него остаётся `tablo.txr`; `Esc` на открытой `F1–F3` сначала закрывает её, не открывая ESC-меню). На АЗС (`BackGas`), СТО (`BackService`) и в `dev_menu` мир остаётся в **живом 3D**.

### 2.3. Реестр экранов и виджетов
- **Front-End (`LOAD.RES`, `menus.rs`)**: `MainMenu` (кольцо `101..108`), `SinglePlayer` (`102`, аркада/симулятор, легковая/грузовик, 3 ползунка, загрузка сейвов с индексированными `72×54` превью `.pl1`), `DriverChoice` (`105`, `logo1..8`, `photo01..51`, CP1251-ввод имени), `GraphicsOptions` (`107`, `video`/`grf`/`dtl`), `Controls` (`103`, таблица `2×11` click-to-rebind, сохранение в `.pl1` `$dev_000`), `Records` (`101`, список `*.tr` + превью `<name>.mvp` `72×54`), `ExitConfirm` (`108`), заглушка `p\MenuPopupA2.msk` для `CMD_DEMO` (`106`) и `CMD_MULTIPLAYER` (`104`).
- **Loading (`COMMON/ind16.RES`)**: `m16\loadpix.txr` + полоса `m16\loadrunner.txr` (`y = 552`), шаговая неблокирующая загрузка.
- **HUD и оверлеи (`COMMON/esc16.RES`, `hud.rs`)**: `m16\tablo.txr` + бегущий пейджер (`20 симв/с`), рамки зеркал, `pause.msk`, нижняя строка `MessTop.txr`, `F1–F3` (`BackF1..F3.txr` + 21 лампочка схемы `up_*`), карта/миникарта (сплайн-дороги шагом `~35 м`, скрытые секретные дороги до открытия `edge.flags & 0x200`, центрированные иконки `I_*`, 24×6 кадров тягача игрока), немодальные `CopterPanel` (`BackOrder`/`BackInfo`/`BackSale`/`BackJob`) и карточки `CopterNotice` (`m16\mess*.msk`).
- **ESC, станции, рация и финал (`esc16.RES`, `menus.rs`, `economy.rs`)**:
  - `EscMenu` (`163..169`, `110`), `EscSave`/`EscLoad` (при входе в ESC делается GPU-даунсемпл `GrabbedScene` в `72×54` под палитру `LOAD.RES`), `EscLeaveConfirm`, `EscSound` (4 громкости `sfxvol`/`midivol`/`engvol`/`skivol`), `EscControls` (`sens`/`power`/`force` и строковый **`autgb=on|off`**, никогда `0`/`1`, для 1:1 совместимости с `Shell_IniFlag`), атомарное сохранение `TRUCK.INI` через `vfs.write_atomic`.
  - `Refuel` (`BackGas.txr`, live-3D, `10 л/с`), `Service` (`BackService.txr`, live-3D, 20 апгрейдов + 8 ремонтов, цены из `restable.sch` в `crates/openkor-world/src/ui_hooks.rs`, 500 мс подсказки `mess[id+26]`), `Exchange` (`F4`, `BackMy.txr`), `CbRadio` + `CbConversation` (`F5`, 5 каналов, заказ машин `27 × 4` окраски), `EndGame` (`BackWin`, `BackLoose1/2/5` + 3 строки рейтинга).
- **`dev_menu` (`dev_menu.rs`)**: `F11` / `` ` ``, 6 вкладок на русском (`Транспорт`, `Игрок`, `Среда`, `Телепорт`, `Отладка`, `Сценарии`), `dev_menu.ini` через `Vfs`, постоянные оверлеи (Mini-HUD с FPS/вызовами/светом, 3D-метки ИИ и ламп).
- **Виджеты (`widgets.rs`)**: кнопки (`Push`/`Radio`/`Check`, состояния `_p/_a/_ap/_pp/_f/_ph`), ползунки `0..=100` с автоповтором (`220 мс` / `35 мс`, шаг `2`), `RetailListBox`, CP1251 `RetailEditBox` (мигающий курсор `300 мс`), `TooltipTracker` (`> 500 мс` hover → `mess[id+26]`, `tip1_{left,midd,right}.msk`), программный курсор `cursor.msk`/`cursor_a.msk`.

---

## 3. Ввод, контроллеры и платформенная оболочка (`openkor-app`)

### 3.1. Цикл `winit` и жизненный цикл (`runtime.rs`, `lifecycle.rs`)
- `DelegateAppRunner` реализует `winit::application::ApplicationHandler` в трёх режимах: `run_app` (desktop), `run_app_with_event_loop` (Android `AndroidApp`) и `run_headless` (детерминированный прогон без ОС/`gilrs`). Блокирующих циклов нет: загрузка мира и симуляция работают пошагово (`step_sim(dt)`).
- `LifecycleMachine` (`lifecycle.rs:22-318`) отслеживает состояния `Uninitialized / Active / Minimized / Suspended / Exiting`, эпоху поверхности (`surface_epoch`), сворачивание в `0×0` без потери `scene_size` и строгий порядок освобождения `suspend_before_drop` (сначала `on_suspended()` с уничтожением GPU-поверхности, затем drop окна — критично для Android).

### 3.2. Клавиатура и мышь (`keymap.rs`, `menus.rs`, `live_game.rs`)
- **Формат хранения клавиш**: как и в оригинале, используются коды **Win32 `VK_*` (`1..=255`)**, хранящиеся в потоке **`$dev_000`** сейва `.pl1` (`KeyBindings376`: 47 основных + 47 дублирующих слотов `i32`). В `TRUCK.INI` привязок клавиш нет (только 24 настройки `[EFFECTS]`), а таблицы `DIK_*` не используются.
- **`winit`-трансляция (`keymap.rs:67-405`)**: физические сканкоды транслируются в Win32 `VK_*` независимо от раскладки (работает на русской раскладке), с корректной обработкой `NumLock`; текстовый ввод в полях `EditBox` идёт через CP1251 + UTF-8 IME.
- **Основные горячие клавиши по умолчанию (`DEFAULT_RETAIL_KEYS`, `menus.rs:159-205`)**:
  - **Вождение**: `↑/↓/←/→` (газ/тормоз/руль), `Ctrl` (сцепление/форсаж), `A`/`Z`/`X` и `1..9, 0` (передачи), `B` (ручник), `Space` (зажигание/стартер), `H` (гудок), `L` / `Ctrl+L` (ближний/дальний свет), `W` (дворники), `T` (сцепка прицепа), `P` (пейджер).
  - **Камера**: `V` (кабина/внешняя), `Home`/`End` (зум), `Del`/`PgDn` (обзор/орбита).
  - **Интерфейс и система**: `M` (зеркало), `Tab` (карта `Выкл → Полная → Мини → Выкл`; в реплее `1×/2×/4×`), `F1..F5` (помощь / машины / состояние / биржа / СВ-радио), `F6` (скриншот `screenshots/ddphotoNNNN.png`, `DEV-029`), `F8`/`F9` (быстрое сохранение/загрузка в слот `mess.txt[103]` — `"Б.СОХР"` в русской локализации, с fallback на `"QSAVE"` и тихим no-op при отсутствии слота как в `Save_FindRecord103`), `Num+`/`Num-` (вход/погрузка и отказ), `Pause`, `Esc` (закрыть `F1–F3` или меню ESC), `Shift+F1` (каркас), `Shift+F2` (FreeCam), `F11`/`` ` `` (`dev_menu`), читы на паузе `SL*`. Служба эвакуации **911** вызывается из ESC-меню (`cmd 166`) или читом `SLRECOVER` (к полицейскому вертолёту отношения не имеет).

### 3.3. Геймпады, рули, FFB и сенсорный ввод (`gamepad.rs`, `input.rs`)
- **`GamepadManager` (`gamepad.rs:463-877`)**: до `MAX_GAMEPADS = 10` устройств (`VirtualGamepad` + отсортированные `gilrs`-устройства на Windows/Linux/macOS; на Android `gilrs` отключён `#[cfg(not(target_os = "android"))]`). Встроенные фильтры `gilrs` выключены — мёртвая зона `0..=40%` (`scale_axis_with_deadzone`) считается централизованно. Определяются типы `DEVTYPE_WHEEL`, `DEVTYPE_GAMEPAD`, `DEVTYPE_JOYSTICK`, есть fallback на сырые оси/кнопки.
- **Профили управления (`ControllerProfile`, `live_game.rs:954-1036`)**: читаются опциональный `kmjin.ini` (`[AXES]`/`[BUTTONS]`) + поток **`.pl1` `$dev_001`** (`0..15`), поддерживаются раздельные и совмещённые педали (`split_pedals`), а также навигация по меню с геймпада (`poll_gamepad_ui_nav`).
- **Force Feedback (`FfbMixer` + `RetailFfbState`)**: `16` слотов эффектов (`Periodic`/`Constant`/`Condition`/`Damper`) и все 6 оригинальных каналов (`offRoad`, `Center`, `Resist`, `Driftage`, `SteerDamage`, `Bounce`, `live_game.rs:1049-1098`).
- **Сенсорный ввод (`AppDelegate::on_touch` → `VirtualTouchControls`)**: при открытых меню касания проксируются в указатель мыши; во время езды работают экранные органы (`draw_touch_overlay`, `hud.rs:2835-2933`): сенсорный руль, педали `BRK`/`GAS` и 6 кнопок (`+`, `CAM`, `CB`, `F4`, `MAP`, `||`).

---

## 4. Осознанные модернизации и открытые ограничения

| Категория | Статус / деталь |
|---|---|
| **Модернизации (осознанно)** | Hor+ 16:9 / ultrawide, одновременные оба боковых зеркала кабины, HiDPI-масштабирование LOD, 64-битные (`12.20`) координаты порталов для 4K/5K, **16× AF + авто-мипмапы** на дорогах, попиксельные отражения мокрого асфальта, авто `depth_bias` (`-2 / -1.0`) на декалях, статическая сетка террейна `192×192` без «прыжков» ROAM, плавный поворот взгляда в кабине. |
| **Stage 5 (запланировано)** | Подключение `_alpha` в `LiveWorldRenderer::render` и `collect_visible_interpolated` + интерполяция поз машин/камеры для разлочки FPS > 60 Гц. |
| **Ограничения платформы / 64-bit** | Все ретейловые ролики `.avi`/`.bne` (`Kotr.avi`, `KotrDemo.avi`, `KotrNewgame.avi`, `trp`/`trml`/`trmm`/`trw`/`trirr`/`trbn`/`trw1.bne`) воспроизводятся нативно в pure-Rust (`openkor-formats::video` + `MoviePlayer`, кодеки `cvid` и `IV50`); `CMD_MULTIPLAYER` (`104`) заглушен до пост-Stage-5 `crates/openkor-net` (см. [multiplayer.md](multiplayer.md)). |
| **Точечные доработки UI / ввода (пост-Stage-5)** | На экране `Controls` (`103`) переключатель устройств заблокирован на `"Keyboard"` (`$dev_001`/`kmjin.ini` работают в рантайме, но не переназначаются из UI); `gilrs 0.11` не имеет бэкенда на Android; `VirtualTouchControls` имеет фиксированный размер кнопок без DPI-масштаба и без кнопок гудка/фар/дворников/прицепа/КПП; `GamepadManager::sync_rumble` синтезирует dual-motor вибрацию вместо аппаратных Spring/Damper-сил руля (`shortcut:` в `gamepad.rs:746`). |
| **Мелкие отличия D3D7 → `wgpu`** | `D3DTSS_BUMPENVMAP` (`bumpcoord`/`V8U8`) пропускается с fallback на `wave` UV (как на картах без EMBM); в `SCENE_WGSL` нет per-light specular-бликов (`specular_enable = false`); `notileu`/`notilev` не разделены по осям (работает общий `notile`, как в `Material_SetStages`). |
