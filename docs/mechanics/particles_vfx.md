# Частицы и визуальные эффекты (VFX) — retail `v8.0` vs `OpenKOR`

Справочник всех систем частиц и визуальных эффектов (VFX) в **Hard Truck 2: King of the Road** (`v 8.0 30.01.03`), описывающий поведение оригинала (`v 8.0 30.01.03`) и чистую Rust-реализацию (`crates/`).

> **Архитектурное разделение в pure-Rust (`openkor`)**:
> В `crates/openkor-scene` (`EffectPool`, `VehGlowTable`, `FaderList`, `draw_compile.rs`) и `crates/openkor-world` (`SparksPool`, `decals.rs`, `weather.rs`) реализованы детерминированные и headless-версии оригинальных механизмов. В волнах `stage4d-4` — `stage4d-6` в `openkor` подключены `VehGlowTable`, `build_object_decal`, 3-слойные фары, B3D-коллбэки VFX, `shadtree0`/`shadtree1`, `Effects_FromSettings`, маски капель `glass_1/2.msk`, баллистические обломки со шлейфами (`BurningDebrisFx`), фонтаны капота (`HoodBlowFountainFx`) и `DustColor`/`Puff_CircleStep` с изолированным presentation-RNG, сохраняя побитовый паритет Oracle v2.

---

## 1. Сводная таблица всех частиц и VFX

| Вид / Эффект | Условие / Триггер | Размеры, объём, время жизни (оригинал `v8.0`) | Процедура оригинала | Rust (`crates/`) | Статус паритета |
|---|---|---|---|---|---|
| **Выхлопной дым** (`msmoke00..`) | `Car_Effects`, при работе двигателя (`rpm` / `throttle`), точка трубы из каталога машин (`.res`/`.b3d`) | `size = 0.25 -> 1.0..2.0`, `life = 0.75 s` (`Effect59c420`, `Puff_BlowStep`), пул `WobObjPool` до `500` | — | `live_game.rs` (`VehicleParticleKind::Exhaust`) | `частично` |
| **Пар / дым торможения и перегрева** (`mvapor00..`) | `Car_Effects` (`Effect_NewVapor`), `state 1..2` / перегрев / пар колёс; гейт `g_wq696070` | `size = 0 -> s*4`, `life = 1.28 s` (`Effect59d4a0`), `Effect_DrawSoftFade` | — | `live_game.rs` (`VehicleParticleKind::Vapor`) | `частично` |
| **Дым повреждений / горящий двигатель** (`msmoke00..`, `burn01..`) | `Car_Effects` (`effect_21568`, `state 1..4`): кривая интенсивности `CarEffect_Curve` | Дым `msmoke`: `life = 0.75..1.5 s`, огонь `burn`: `Effect59c6c0` `size = s*0.5 -> s*2`, `life = 0.8 s`; + `Fx_SparksByStrength` | — | `live_game.rs` (`DamageSmoke`, `EngineFire`), `vehicle.rs` (`effect_21568`) | `частично` |
| **Пыль из-под колёс** (`dust00..`) | `Car_Effects` / `Fx_WheelDust`: колесо на грунте/обочине (`mat.kind0 == 1`, скорость > порога); гейты `g_wq696030` и `Fx_TruckStill` | `size = (0.1 + 0.05*v) .. 3.5`, `life = 3.0 s`, лимит `g_sparkLimit671700` (`200` при `GeometryKey==0`, иначе `100`, на 60+ FPS в оригинале давал волны), палитра `DustColor` (`252..254`), `SmokePuff_Step` (без вращения UV) + отсечка `Sprite_DrawStrip` (`depth > 1.0`) | — | `live_game.rs` (`WheelDust`, `retail_dust_color_tint` `252..254`, `SmokePuff_Step` без вращения UV, нормировка под `20 Hz`, FIFO-кап `512`, гейт `Fx_TruckStill`, `depth > 1.0` + мягкий fade вблизи камеры) | `1:1+` (исправлен 60 Hz-пульс и мерцание в кабине) |
| **Водные брызги / шлейф в дождь и воду** (`dust00..` / `mvapor00..`) | `Fx_CrashBurst` (`Car_Step`): `touching && !airborne && stillness > 0.2`, флаги воды (`flag_1204`) или мокрого асфальта (`kind1 in {4,7,9}`) | `size = 0.15..`, `5` коэффициентов (`4.31`, `2.586`, `0.862`, `5.0`), `Puff_DriftStep` | — | `live_game.rs` (`on_crash_burst` -> `WaterSpray`), `vehicle.rs` | `частично` |
| **Фонтан гравия / травы из-под колёс** (`Fountain`) | `Car_Step` (`in_mode == 1`, `sync_flags & 4`, `mat.kind1 in {2, 6}`, пробуксовка) | `10` потоков × `10` точек = `100` частиц/выброс, скорость `sqrt((1 + 0..9*0.02) * (range/7) * 0.2)`, цвета `0xFF1E1E1E..0xFF646464` (грунт) / `..0xFF323C1E` (трава) | — | `live_game.rs` (`SprayDropFx`, кап `2048`), `vehicle.rs` (`on_wheel_spray`) | `частично` |
| **Обломки столкновений** (`crPart1..`) | `Car_Hit` -> `Fx_DebrisBurst` (`cnt > 0`); также `Blow_Construct` | `size`, случайный кадр `crPart1..N`, вращение `(1..2)*pi rad/s`, гравитация `-9.81 m/s^2`, `life = 3.0 s` (`Debris_Construct`) или `4.0 s` (`Debris2_Construct`) | — | `live_game.rs` (`DebrisChunkFx`, кап `256`), `vehicle.rs` (`DebrisBurst`) | `частично` |
| **Взрыв мины** (`mnBlow` / `Explosion_Construct`) | Наезд колеса на мину (`Car_TakeContacts`) | `SkyEffect_Construct`: сетка `n×n` кадров, `quadCount = 4` (или `1`), `size` и длительность из триггера мины | — | `live_game.rs` (`MineExplosionFx`, кап `32`) + `FireFlashLightFx` | `проверить в A/B` |
| **Взрыв капота** (`Blow_Construct` / `blowkapot0..3Sound`) | `Car_Effects` (`Effect_Start4d9460`), критический перегрев/пожар двигателя | `EffBlowTask` (`0.3 s`): каждый тик метает `EffFireTask` вверх (`+5 m/s` + случайный вектор), `life = 0.1 + rand*1.526e-6`; звук `blowkapot*` | — | `live_game.rs` (`HoodBlowFountainFx` `0.3 s` + 6 `crPart` + 3D `blowkapot3Sound`) | `1:1` (`stage4d-6`) |
| **Взрыв АЗС (3 колонки)** (`BlowProcessBenzo`, `mnBlow3`, `mnFire`) | Столкновение с колонкой АЗС (`Glow_Construct`) | 3 точки `(-8,1,1)`, `(0,1,1)`, `(8,1,1)`, задержки `i*4.0 ± 1.5 s`, взрыв `Fx_ExplosionStep` + баллистические горящие обломки `Effect59f070` с дымовым шлейфом `Effect59bb90` каждые `0.1 m` + 2 столба огня `EffFireTask` (`60..90 s` с искрами + `30..45 s`) | — | `native_host.rs` (`BlowProcessBenzo`), `live_game.rs` (`GasPumpBurstFx` + `BurningDebrisFx` + `GasPumpFireColumnFx`) | `1:1` (`stage4d-5/6`) |
| **Взрыв бензовоза (14 взрывов + 12 огней)** (`BlowProcessTank`) | `CarEffect_Start` / `CarEffect_StartFlasher` для машины класса `3` (бензовоз) | 14 фиксированных точек с таймингами `k*1.5 ± 0.23 s` -> `SmokeCloud_Construct` (`Fx_BurstStep`) + 12 столбов `EffFireTask` (`15..20 s`) + `EffTankNotify` | — | `live_game.rs` (`tanker_explosion_started`, многоточечные взрывы + `BurningDebrisFx` + огни `15..20 s`) | `1:1` (`stage4d-4/6`) |
| **Пыль от попаданий пуль в землю** (`bulletDust`) | `Bullet_Fly` (выстрел вертолёта, попадание не в машину) | `Explosion_Construct`: `size = 0.5 m`, `3×3 = 9` кадров, `0.1 s/кадр` (`0.9 s` всего), `quadCount = 4` (или `1`) | — | `live_game.rs` (`BulletDustFx`, кап `48`), `native_host.rs` | `1:1` (геом. `проверить в A/B`) |
| **Листья и вихри пыли ветра** (`CWindDebris`: `leave01..04`, `dust02`) | `Weather_LampRain`: при ветре/дожде, гейты `g_wq696038`, `g_wq696050` | Листья: `size 0.075..0.15`, `life 1..3 s`, скорость до `10`; пыль: `size 0.2..0.25`, `life 1..3 s`, дистанция до `42 m` | — | `world_emitters.rs` (`WindParticlesVisuals`: `256` листьев, `128` пыли) | `частично` |
| **Искры столкновений / трения / пуль** (`SparksPool`) | `Fx_Skid1`/`Fx_Skid2` (`len = min(|v|*6, 100)`), `Fx_SparkBurst` (`5` искр), `Bullet_Fly` по кузову, `Car_Effects` пожар | Пул `256` активных, `4095` отрезков/кадр (`131040 B / 32`), `20%` острый конус + `80%` широкий, `g = -4.81 m/s^2`, `life = 1.0 s`, при отскоке `30%` дочерних (`life = 0.3 s`), `D3DPT_LINELIST` FVF `66` | — | `openkor-world/src/sparks.rs` (`1:1`), в `live_game.rs` симуляционный пул + отдельный `bullet_sparks` | `1:1` |
| **Сценовая сварка** (`$$WeldingSparkles`) | B3D callback-узел `$$WeldingSparkles` в зоне видимости | Вызывает `Fx_Skid1` со случайным вектором (`0.2..0.6`, разброс `16`), частота кадрами | — | `openkor-scene/src/visibility.rs`, `live_game.rs` | `1:1` (`stage4d-4`) |
| **Придорожные люди-биллборды** (`$$People`, `people%d`) | B3D callback-узел `$$People` (`PeopleNode`) | Камеро-ориентированный квад (`Fx_ReflectionQuad`), Pass-1 Z-sort + `z_write_enable` + `alpha_test > 15` | — | `openkor-scene/src/visibility.rs`, `openkor-render/src/scene_submit.rs` | `1:1` (`stage4d-4/5`) |
| **Следы шин** (`EffTrail`: `trace0`, `trace1`) | `Car_TakeContacts` -> `Trail_Follow` при `slip_mark != 0` и `trails_enabled` | `10` кольцевых слотов × `2` буфера (`trace0`/`trace1`) × `1200` вершин (`200` квадов/слот = `2000` на материал), подъём по рельефу `Fx_SegmentDistance + 0.1 m`, шаг `>= 0.2 m` | — | `live_game.rs` (`push_trail_sample_projected` с поугловой проекцией на рельеф, гейт `fx_q.skidmarks`) | `1:1` (`stage4d-5`) |
| **Тени автомобилей** (`effect_Shadow`) | `Fx_CarShadows` / `Fx_Shadow(..., tree=0)`, гейт `g_wq696034` | `Decal_BuildOnObjects` (`<= 216` вершин, `<= 40` треуг., `Z_OFFSET = 0.1`, шаг `0.2`, отсечка `±3.0 m` по высоте, `0.349 rad` острые грани), дальность `30 m` (затухание `22.5..30 m`) | — | `live_game.rs` + `world_emitters.rs` (`build_object_decal` на 3D-мостах + точная плоскость уклона) | `1:1` (`stage4d-5`) |
| **Тени деревьев** (`shadtree0`, `shadtree1`) | `Fx_Shadow(..., tree=1)`, статические/процедурные деревья | Материал `shadtree0`/`shadtree1` (`flags \|= 0x40200`) | — | `world_emitters.rs` (`retail_tree_shadow_spec`, `append_tree_shadow_quad`), `live_game.rs` | `1:1` (`stage4d-5`) |
| **Дождь (`CRain`) и снег (`CSnow`)** | `Weather` (`rain_level > 0`), `Fx_MistStep` / `Fx_ShaftsStep` | Адаптивный лимит частиц по FPS: `clamp((fps - 5)*130 + 50, 50, 2000)` (`EffMeshRenderer` кап `2000`), высота полосы дождя `0.7..` (`Shafts_Draw`: 3 вершины/штрих), материалы `rain` / `snow` | — | `world_emitters.rs` (`PrecipitationVisuals`, `MAX_FALLING = 2000`, `Effects_FromSettings`) | `1:1` (без legacy FPS-даунскейла) |
| **Брызги дождя на дороге/воде и наземный снег** (`CDrops`: `drop`, `snow`) | `Precip_Step` (`rain_level > 0`, `g_wq696060`/`696080`) | `4` пула `EffSparksPool` по `1000` слотов: `pb40` (дорога), `pb44` (вода), `pb48` (брызги), `pb52` (наземные снежинки `Rain_DrawStreaks`, размер `0.19`) | — | `world_emitters.rs` (`MAX_SPLASHES = 900`, 4-й пул `pb52` наземного снега подключён) | `1:1` (`stage4d-4`) |
| **Капли на лобовом стекле и дворники** | `Windscreen_Frame` + `Flake_Step` + `Dial_Update` (вид из кабины, дождь) | До `256` активных стекающих капель, `rain_rate = 20.0`, `Gfx_MarkPixel` (`alpha = 0xF` в `256×256` `glass.txr`) + живое волновое преломление экрана в `128×128` `glass_env.txr` (`env3`), сушка `drySteps` только после окончания дождя, дворник `-0.356..pi/2` со скоростью `3*pi/4 rad/s` | — | `openkor-world/src/weather.rs` + `openkor-render` (`capture_glass_refraction`) + `live_game.rs` (`WindscreenRainState`) | `1:1` |
| **Молния и вспышка неба** | Гроза (`Weather_Frame` -> `Lightning_Construct`, `Wea_Lightning`) | `SkyEffect_Construct`: `7` кадров (`8×1` атлас), `0.1 s/кадр`, `0.7 s`, ширина `k`, высота `4*k`, `flags \|= 0x100`, на `count == 0` палитра неба `[8]` -> `RGB(235, 235, 255)`, гром на `elapsed >= duration` (`vol = 0.8`) | — | `world_emitters.rs` (`render_lightning_bolt_world`, sky strobe) + `live_game.rs` (`LightningBoltFx`, кап `4`) | `1:1` (позиционирование `проверить в A/B`) |
| **Солнечные блики (Lens Flare)** (`sun_s0..8`) | `Sun_FlareStep` (видимость солнца в кадре, не скрыто флагом `64`) | `glow0` на дистанции `50 m`, до `8` колец вдоль луча или мигающее кольцо (флаг `4`, `10 Hz`) | — | `openkor-world/src/weather.rs` + `world_emitters.rs` (`WeatherVisuals`) | `1:1` |
| **Морская пена / брызги волн** (`MarineParticlePool`) | `MarineGrid`: амплитуда волны в `[1.2, 1.45]` и гребень `height > 0.95` | `17` частиц/выброс, пул `50` облаков × `120` точек (`D3DPT_POINTLIST`, FVF `66`), `lifetime = 8000 ms` (дефолт конструктора `6000 ms`), `floor_z = -0.5`, яркость `[0.5, 1.0]` | — | `openkor-marine/src/particles.rs` + `world_emitters.rs` (`MarineRenderer`) | `1:1` |
| **Блики фар / стоп-сигналов / заднего хода** (`Dust_Puffs`, `Fx_GlowDraw`) | `Car_LampShadows`: включённые фары/стоп/задний ход | Пара спрайтов `kind 0` (вращающийся блик) + `kind 1` (наклонный вертикальный луч), материалы `mat_lg_head`, `mat_lg_stop`, `mat_lg_rvrs`, затухание в тумане `0.5*fogStart..fogEnd` | — | `world_emitters.rs` + `openkor-scene` (`kind 0` + `kind 1`, гейт `fx_q.glare_ext`) | `1:1` (`stage4d-5`) |
| **Объёмный конус света в тумане/дожде** (`Car_ScrapeSparks`, `VehGlowTable`, `Splash_Draw`) | `Car_LampShadows`: ночь/туман/дождь | `VehGlowTable` (`50` слотов, `6` плоскостей отсечения): `30..50` частиц `mat_l_noiseHEAD` на фары, `5..9` частиц `mat_l_noiseSTOP` / `mat_l_noiseRVRS` | — | `openkor-scene` (`VehGlowTable`) подключён в `live_game.rs` Pass 5.1 | `1:1` (`stage4d-5`) |
| **Проекция луча фар на дорогу** (`Fx_Beam`: `effect_Refl32`, `effect_Refl3`) | `Car_LampShadows`: ночь/туман/дождь (`stillness > 0.2`), гейт `g_wq696068` | `2` треугольника, проецируемых на землю (радиус до `30 m`) с проверкой стен лучами | — | `live_game.rs` + `world_emitters.rs` (отсечка по вертикальным стенам `clip_headlight_ray_hit`) | `1:1` (`stage4d-4/5`) |
| **Мигалки полиции** (`CopGlowRed`, `CopGlowBlue`) | `Car_LampShadows`: активная полицейская машина | Переключающиеся красный/синий блики + динамические прожекторы | — | `world_emitters.rs` (`build_police_siren_spotlights`, `build_police_siren_glow_instances`, `build_world_rear_and_siren_glares`) | `1:1` |
| **Огни и вспышки выстрелов вертолёта** (`PoliceCopter`) | Ночь (`!(6..=21)`), стрельба (`GunLeftKey`/`GunRightKey`) | `5` B3D-переключателей на модели `k50`: `SearchLightKey`, `BlinkLightKey`, `StaticLightKey`, `GunLeftKey`, `GunRightKey`; трассеров пуль и вихря от винта в оригинале нет | + `Copter_UpdateLights` | `openkor-world/src/copter.rs` (`render_switch_overrides`) + `live_game.rs` (добавлен синтетический блик прожектора) | `1:1` |
| **Статические и динамические блики фонарей/зданий** (`$$DynamicGlow`, `$$StaticGlow`) | B3D callback-узлы на карте, пул `100` слотов `EffGlow116` (`GlowNode`, квадрат `11×11`) + `100` слотов `TwinsCollector0` | Типы `0..9`: `Glow_Add` / `Glow_Add2`, до `6` сопутствующих ореолов + ядро (`Fx_GlareDraw`), дальность от `70 m` / `100 m` / `500 m` | — | `openkor-scene/src/visibility.rs` + `draw_compile.rs` (`compute_fx_glare_quad`), `live_game.rs` | `1:1` (`stage4d-4`) |
| **Затухающие вспышки освещения** (`FaderList` `"ThrowLamp"`) | `Sparks_Burst` (`strength = n * 0.01 >= 0.05`, `dur = 0.5 s`), взрывы | Линейный спад `alpha = 1 - (now - start)/dur`, цвет `(1.0, 0.941176, 0.745098)`, отсечка `strength < 0.05` | — | `openkor-scene/src/faders.rs` + `native_host.rs` (`fader_lights`) + `live_game.rs` Pass 2 | `1:1` |
| **Менеджер 8 активных источников света** (`EffLightMgr`) | Каждый кадр рендера (`Lights_Choose`) | До `255` кандидатов, сортировка по приоритету (тип, яркость, дистанция спота, фейдер), включение top-`8` | `Lights_Choose` | `openkor-scene/src/lighting.rs` + `live_game.rs` Pass 2 | `1:1` |

---

## 2. Семейство 1: `EffectPool` / биллбордные частицы, транспорт, взрывы и ветер

### 2.1. Архитектура оригинальных пулов (`WobObjPool`) и материалов
- В `WorldHandlers_Create` инициализируются **17 обработчиков пулов `WobObjPool`** (`g_6f6a7c..g_6f6abc`), каждый с фиксированным размером **500 слотов** (`With500`), обслуживаемых общей задачей с приоритетом `15`.
- Загрузка материалов в `Effects_Init` из модуля `common` (`g_lib696200`) и библиотеки фар (`g_lib696204`):
  - `msmoke00..` (двузначные индексы для `0..9`, затем `%s%d`), `alpha = 1.0`, `flags |= 0x40220` (полупрозрачность + отключение записи в Z + биллборд).
  - `mvapor00..`, `alpha = 1.0`, `flags |= 0x40220`.
  - `dust00..`, `alpha = 1.0`, `flags |= 0x40220`.
  - `burn01..`, `alpha = 1.0`, `flags |= 0x40220`.
  - `leave01..`, `alpha = 1.0`, `flags |= 0x40220`.
  - `crPart1..`, цвет палитры `249`, `flags |= 0x41200`.
  - Материалы фар: `mat_l_noiseHEAD`, `mat_lg_head`, `mat_lg_rvrs`, `mat_lg_stop`, `mat_l_noiseSTOP`, `mat_l_noiseRVRS`, `alpha = 1.0`, `flags |= 0x40220`.
  - Тени: `effect_Shadow` (из `trucks`) и `shadtree0` (из `common`), `flags |= 0x40200`.
- **Режимы затухания `WobEffect`**:
  - `Effect_DrawFade`: `alpha = min((1 - rem/dur) * 0.8, 0.8)` (линейный спад от `0.8` к `0.0` по мере старения? Внимание: `rem = dur - elapsed`, значит `1 - rem/dur = elapsed/dur` — в `openkor-scene` учтено точное направление знака `remaining = (dur - elapsed)/dur`, см. `world_objects.cpp:615`: `(1 - (dur - elapsed)/dur) * 0.8`, т.е. используется обратный `elapsed` от `dur` к `0`!).
  - `Effect_DrawSoftFade`: `alpha = min((1 - rem/dur) * 0.6 + 0.2, 0.8)`, сбрасывает флаг `0x1000`.
  - `Effect_DrawTinted`: фиксированная `alpha = 0.86` (`0x3f5c28f6` / `1063004406u`), устанавливает `flags |= 0x1000` и индекс цвета палитры `252..254`, обновляемый задачей `DustColor`.

### 2.2. Кинематика частиц транспорта, пыли и брызг
- **Выхлоп (`Effect59c420` / `Puff_BlowStep`)**: стартовый размер `0.5 * s`, конечный `4.0 * s`, `life = 0.75 s`. Замедление `k = 3.0 m/s^2`, скачок торможения до `k = 20.0 m/s^2` при удалении > `15.0 m` от точки старта. Вектор вращения `spin` (длина `0.01`) вращается вокруг `vel` со скоростью до `±10.9956 rad/s` и растёт по `dt`; ветер добавляет `0.05 * wind_level` вдоль оси `+Y`. Углы UV закручиваются пропорционально `f^2 * dt`.
- **Огонь двигателя (`Effect59c6c0`)**: `size = 0.5*s -> 2.0*s`, `life = 0.8 s`, торможение `15.0 m/s^2`, вращающийся UV (`radius = sqrt(2)/2 = 0.707107`).
- **Пар (`Effect59d4a0`)**: `size = 0 -> 4.0*s`, `life = 1.28 s`, `Effect_DrawSoftFade`.
- **Пыль из-под колёс (`Fx_WheelDust` -> `Spark_Construct2`)**:
  - Создаёт прямоугольный биллборд с `w = 2*a3 -> 2*a4`, `h = a3 -> a4`, боковой осью длины `0.5` и случайным спином.
  - Жёсткий счётчик `g_sparkCount6f6a6c` ограничен `g_sparkLimit671700` (`200` при `GeometryKey == 0`, `100` при высоком/упрощённом `GeometryKey != 0`).
  - Тип поверхности выбирает индекс палитры `252`, `253` или `254` (`DustColor`), цвет вычисляется по текущему освещению/поверхности.
- **Водный шлейф (`Fx_CrashBurst` -> `Puff_DriftStep`)**:
  - Вызывается в `Car_Step` для каждого касающегося колеса при `weather.world_stillness() > 0.2`, флагах `fl = (flag_1204 ? 2 : 0) | (wet_road ? 1 : 0)`, где `wet_road = (mat.kind0 == 1 && mat.kind1 in {4, 7, 9})`.
  - В `Puff_DriftStep` скорость ограничена уровнем ветра, высота зажата снизу `z >= z0 + h/3` (`0.33333`).
- **Фонтан гравия / травы (`Gauge_Create` -> `Fountain_Construct` -> `Stream_Construct`)**:
  - Срабатывает в `Car_Step` (`vehicle.rs:5595-5678`) при `in_mode == 1`, `sync_flags & 4`, `!tipped`, `mat.kind0 == 1 && mat.kind1 in {2, 6}` и ненулевом флаге пробуксовки колеса (`sync_wheel_flags[k] != 0`).
  - Дальность нарастает: `t = min(1.0, sqrt(dt_spray * 1.25))` (кап `0.8 s`), `span = 2*t + 0.2`, вектор направлен назад по колесу с подъёмом `+0.3` по Z.
  - `Fountain_Construct` создаёт `10` потоков (`MedStream184`), в каждом `10` точек (`PointCloud_Construct`, итого `100` точек), разброс по азимуту `±pi/4` (или `±pi/2` при `wide`), скорость `sqrt((1 + (rand()%10)*0.02) * (span/7) * 0.2)`, минимальный подъём `lift >= 0.1`. Палитра: `{0xFF1E1E1E, 0xFF646464}` (грунт/песок) или `{0xFF1E1E1E, 0xFF323C1E}` (трава, `alt = 1`).
- **Обломки (`Fx_DebrisBurst` -> `Debris_Construct` / `Debris2_Construct`)**:
  - Материалы `crPart1..N`, случайный кадр, `Debris_Construct`: `life = 3.0 s`, гравитация `-9.81 m/s^2`, вращение `(1 + rand/32767) * pi rad/s`. `Debris2_Construct`: `life = 4.0 s`, линейное торможение `3.0 m/s^2`, `Puff_CircleStep` (радиус орбиты `0.025 * |v|`, нижний зажим `z >= z0 + 0.25`).

### 2.3. Взрывы, пожары, пули и ветер
- **Взрыв капота (`Effect_Start4d9460` / `Blow_Construct`)**:
  - Длится `0.3 s`. На каждом тике порождает `EffFireTask` (`Fire_Construct`) в случайной точке вокруг капота со скоростью `dir + (0,0,5)` и временем жизни `0.1 + rand * 1.5259e-6`. Звуки `blowkapot0..3Sound`.
- **Взрыв АЗС (`BlowProcessBenzo`, `Glow_Construct`, `Fx_ExplosionStep`, `SmokeBurst_Destroy`)**:
  - Три топливные колонки в локальных координатах АЗС: `(-8, 1, 1)`, `(0, 1, 1)`, `(8, 1, 1)`. Порядок детонации зависит от `kind` (`0`: `0->1->2`, `1`: `1 -> случайно(0,2)`, `2`: `2->1->0`). Тайминги: `t_i = i * 4.0 + (r2 - r1) * 1.5` (в секундах).
  - Каждая колонка запускает взрыв `mnBlow3` + `Fx_SmokePuffs` + серию баллистических горящих обломков **`Effect59f070`** (`life = 100 s` до падения на землю, при пролёте каждые `0.1 m` рождают шлейфовые облака дыма `Effect59bb90`) + звуки `blowgazstation0..3Sound`.
  - По завершении взрыва (`SmokeBurst_Destroy`) в точке `local_pos - (0, 0, 1)` спавнятся **два** столба огня `EffFireTask` (`mnFire`): длительность `60..90 s` (с периодическими искрами) и `30..45 s` (без искр), а также задача `BenzoNotify` на `max(h1, h2)`.
- **Взрыв бензовоза (`BlowProcessTank`, `Effect_New4daf40`, `Fx4daf40_Construct`, `Wreck_Frame`)**:
  - Запускается из `CarEffect_Start` и `CarEffect_StartFlasher`, если класс машины в каталоге `== 3` (цистерна/бензовоз).
  - **14 фиксированных точек** вдоль кузова (`k_fx4daf40`) с задержками `t_k = k * 1.5 + (r2 - r1) * 0.23` (`k = 0..13`), полное время задачи `max(t_k) + 2.0 s`. В каждой точке создаётся `SmokeCloud_Construct` (`Fx_BurstStep`: волна из `20` `Fx_SmokePuffs`, `15` горящих обломков `Effect59f070`/тик и `15` дымов/тик) и случайный звук из пары `blowgazstation0/1Sound`.
  - При `t > 3.0 s` (`f656 = 0x40400000`) однократно спавнятся **12 столбов огня** `EffFireTask` вдоль цистерны с длительностью `15.0 + rand * (5.0 / 32767.0)` = **`15..20 s`** и `EffTankNotify` на максимум их длительностей.
- **Попадание пули вертолёта (`Bullet_Fly`)**:
  - Пуля — мгновенный рейкаст (`Query_4e7476`), **3D-трассера в оригинале нет**.
  - Попадание в автомобиль: импульс + вращение + `Veh_54efb0` (искры трения в точке попадания) + вероятностный поджог (`Vehicle_StartFlasher21568`).
  - Попадание в землю/статику: `Explosion_Construct(..., size = 0.5, mat = "bulletDust", n = 3, frameTime = 0.1)` — атлас `3×3` (`9` кадров, `0.9 s`), `4` пересекающихся квада (или `1` при `view_kind == 1`).
- **Листья и пыль ветра (`CWindDebris`, `Weather_LampRain`)**:
  - Работает по ветру/погоде при `g_wq696038` / `g_wq696050`.
  - Листья (`leave01..04`): `size = 0.075..0.15`, `life = 1..3 s`, скорость до `10 m/s`.
  - Вихри пыли (`dust02`): `size = 0.2..0.25`, `life = 1..3 s`, радиус спавна перед камерой до `42 m`.
  - В Rust (`crates/openkor-render/src/world_emitters.rs` -> `WindParticlesVisuals`): `MAX_LEAVES = 256`, `MAX_PUFFS = 128`, включаются только при `detail_level > 20 && quality_level > 20`.

---

## 3. Семейство 2: Искры (`SparksPool` и `$$WeldingSparkles`)

### 3.1. `SparksPool` (`crates/openkor-world/src/sparks.rs`)
- **Ёмкость**: `SPARK_POOL_CAP = 256` активных частиц, максимум **`4095` отрезков** за кадр (`131040 B / 32 B` на отрезок в).
- **Генерация залпа (`Sparks_Burst`)**:
  - Триггеры: `Fx_Skid1` (`level > 0.5`) и `Fx_Skid2` (`level > 0.5`) передают `count = min(|v| * 6.0, 100)`; `Fx_SparkBurst` даёт `5` искр со скоростями `0.5..1.5 * v`; `Fx_SparksByStrength` — искры при пожаре/ударе; `Bullet_Fly` по кузову.
  - Распределение залпа: **20%** искр — узкий направленный конус вдоль скорости; **80%** — широкий веерный конус.
  - Одновременно `Sparks_Burst` запускает фейдер динамического освещения `Fader_Start` с силой `strength = count * 0.01` и длительностью `0.5 s` (при `count >= 5`, т.е. `strength >= 0.05`).
- **Интеграция (`Sparks_Frame`)**:
  - Гравитация `g = -4.81 m/s^2` (`0xc099eb85`), сопротивление воздуха `0.95` на шаг, базовое время жизни `1.0 s`.
  - При столкновении с геометрией (отскок): с вероятностью **30%** порождаются дочерние искры с временем жизни **`0.3 s`**.
- **Рендер (`Sparks_DrawLines`)**:
  - Режим `D3DPT_LINELIST` (`2`), вершинный формат FVF `66` (`XYZ | DIFFUSE`), `D3DRENDERSTATE_CLIPPING = 1`, аддитивный/яркий материал искр (переход цвета голова -> хвост интерполируется по возрасту).
  - Вектор хвоста: `tail = clamp(vel * (-0.04), max_len = 0.25 m)`.
- **Статус в Rust**: `crates/openkor-world/src/sparks.rs` реализует `SparksPool` **1:1** (включая `FaderList`). В `openkor` (`live_game.rs`) рендерятся и основной `host.world.sparks`, и отдельный presentation-пул `bullet_sparks` для попаданий пуль (чтобы не менять симуляционный RNG).

### 3.2. Сценовые сварочные искры (`$$WeldingSparkles`)
- Регистрируются в `Effects_Init` как B3D-callback `$$WeldingSparkles` -> `Fx_ScrapeSpark`.
- При попадании узла в видимость вызывает `Fx_Skid1` со случайным вектором амплитуды `0.2..0.6` и множителем `16.0`.
- **Статус в Rust**: подключено **1:1** в `stage4d-4` (`openkor-scene/src/visibility.rs` собирает `welding_emitters`, `live_game.rs` вызывает `push_skid_sparks`).

---

## 4. Семейство 3: Следы шин (`EffTrail`) и наземные декали / тени

### 4.1. Следы шин (`Trail_Construct`, `Trail_Follow`, `Trail_Emit`)
- **Структура**: `10` кольцевых слотов (`EffTrailNode`), каждый хранит `2` вершинных буфера под материалы **`trace0`** (асфальт) и **`trace1`** (грунт/грязь), оба с флагом `0x40000` (без записи в Z / декаль). Вместимость буфера: `1200` вершин = `200` квадов на слот (итого до **`2000` квадов на материал**).
- **Триггер**: `Car_TakeContacts` (`vehicle.rs:4186-4212`) при `(sync_flags & 16) != 0`, включённых следах (`trails_enabled_6961f8`) и `slip_mark_13520[j] != 0` для ведущего колеса `j`.
- **Геометрия**: новый сегмент добавляется при смещении колеса `>= 0.2 m`. В `Trail_Emit` каждый угол квада проецируется на геометрию дороги/ландшафта через `Fx_SegmentDistance` и поднимается на **`+0.1 m`** над поверхностью для исключения Z-fighting.
- **В Rust (`openkor`)**: `live_game.rs` хранит `VecDeque<SkidmarkQuadFx>` с общим лимитом **`4096` квадов** (материалы `trace0`/`trace1`, `z_write_enable = false`, освещение включено, гейт `fx_q.skidmarks`), с поугловой проекцией на рельеф через `push_trail_sample_projected` (`stage4d-5`).

### 4.2. Тени автомобилей и деревьев (`Decal_Build`, `Decal_BuildOnObjects`, `Fx_CarShadows`)
- **Лимиты полигонов**: `MAX_DECAL_VERTS = 216`, `MAX_DECAL_TRIS = 40`, смещение вверх `Z_OFFSET = 0.1 m`, поперечный шаг разбиения `ACROSS_STEP = 0.2 m`, допуск разброса высот `MEAN_H_TOL = 3.0 m`, порог острых граней `0.34906585 rad` (`20°`).
- **Дальность и затухание (`Fx_CarShadows`)**: тени машин активны при `g_wq696034` (`grf > 0 && dtl > 20`) в радиусе до **`30.0 m`** с плавным затуханием от `22.5 m` до `30.0 m`.
- **Материалы**: `effect_Shadow` (из `trucks`, `flags |= 0x40200`) для машин, `shadtree0` / `shadtree1` (из `common`, `flags |= 0x40200`) для деревьев.
- **В Rust (`openkor`)**: `crates/openkor-world/src/decals.rs` реализует **обе** функции (`build_ground_decal` и `build_object_decal` 1:1); в `stage4d-5` `live_game.rs` и `world_emitters.rs` переведены на `build_object_decal` (тени машин на 3D-мостах/уклонах) и подключены тени деревьев (`shadtree0`/`shadtree1`).

---

## 5. Семейство 4: Погодные визуальные эффекты

### 5.1. Дождь (`CRain`) и снег (`CSnow`)
- **Инициализация (`Sky_Construct`)**: создаёт `EffMistTask` (приоритет `98`), материал `rain` или `snow` (`alpha = 1.0`, `flags |= 0x40002`), `EffMeshRenderer` ёмкостью **`2000`** частиц, привязанный к узлу `rain_key` (fallback `afterThis`).
- **Адаптивное число частиц (`Fx_MistStep`, `Fx_ShaftsStep`)**:
  - Динамический бюджет по текущему FPS: `count = clamp((fps - 5) * 130 + 50, 50, 2000)` ( = 5` = 130` = 50`).
  - Рендер штрихов дождя (`Shafts_Draw`): каждая капля рисуется как **3-вершинный вытянутый треугольник/штрих**, расширяющийся с дистанцией от камеры.
- **В Rust (`world_emitters.rs`)**: `PrecipitationVisuals` использует фиксированный кап `MAX_FALLING = 2000` с масштабированием по `rain_level` (без FPS-адаптации).

### 5.2. Брызги дождя на дороге/воде и наземный снег (`CDrops`)
- `EffPrecipTask` держит **4 пула `EffSparksPool` по `1000` слотов** каждый:
  1. `pb40`: брызги `drop` на дороге — берутся из двух колец попаданий: `ringA` (вокруг колёс игрока) и `ringB` (сектор обзора перед камерой, до `30..50 m`).
  2. `pb44`: брызги `drop` на поверхности моря (высота из `MarineTask`).
  3. `pb48`: квадратные всплески (`drop`).
  4. `pb52`: наземные/низколетящие снежинки (`snow`), отрисовываемые `Rain_DrawStreaks` с размером `0.19` (`0.76 * 0.25`) и альфой `191.25 / 255 = 0.75`.
- **В Rust (`world_emitters.rs`)**: `PrecipitationVisuals` ограничивает брызги до `MAX_SPLASHES = 900`, `HIT_RING_CAP = 64`, темп спавна `420/s`, время жизни `SPLASH_MAX_AGE = 0.15 s`; 4-й пул наземного снега `pb52` (`Rain_DrawStreaks`) подключён в `stage4d-4`.

### 5.3. Капли на лобовом стекле и дворники (`Windscreen_Frame`, `Flake_Step`)
- Активно только в виде из кабины при дожде; на 16-битную ARGB4444 текстуру стекла (`glassSurf`) ставятся статичные капли (`dropTex`) и спавнятся стекающие `WeatherNode` (`splashTex`).
- **Параметры**: максимум `256` активных стекающих капель, `RAIN_RATE = 20.0`, поправка от скорости машины (`<= 20.0 m/s`), каждая капля за кадр падает вниз с боковым дрейфом (`rand()%8 - 4`) и ставит `3` отметки вдоль трека.
- **Высыхание**: при флаге `32` раз в `5` кадров уменьшает 4-битную альфу (`bits 12..15`) каждого пикселя стекла на `1` в течение `drySteps`.
- **Дворники**: качаются от `wiperMin = -0.3561945 rad` до `pi/2` со скоростью `3*pi/4 rad/s` (`2.3562 rad/s`), стирая линии на `glassSurf` с угловым шагом `g_wd64d0b8 ≈ 0.00314 rad`.
- **Оригинальный квирк**: в `Flake_Step` при уходе капли за край стекла декрементируется счётчик активных капель; в `openkor-world/src/weather.rs` и `live_game.rs` (`WindscreenRainState`) кинематика капель и дворников перенесена **1:1**.

### 5.4. Молния, вспышка неба и солнечные блики
- **Молния (`Lightning_Construct`, `Wea_Lightning`)**:
  - `SkyEffect_Construct`: вертикальный биллборд (`quadCount = 1`) шириной `k` и высотой **`4 * k`** ( = 4.0`), текстурный атлас `8×1`, проигрываются **`7` кадров** по `0.1 s` (итого `0.7 s`), материалу выставляется `flags |= 0x100` (самосветящийся/без освещения).
  - На кадре `count == 0` палитра неба (`rgb[8]`) подменяется на **`RGB(235, 235, 255)`**, на `count == 1` восстанавливается из сохранённого буфера `g_wea6fd7dc`.
  - Гром проигрывается однократно при `dt + elapsed >= 0.7 s` с громкостью `0.8`.
- **Солнечные блики (`Sun_FlareStep`)**:
  - Главный ореол `glow0` ставится на расстоянии `50.0 m` по направлению солнца; `strength` зависит от угла камеры. При отсутствии флага `4` вдоль оси экрана расставляются до **`8` колец** (`sun_s0..8`); при флаге `4` переключается мигающее кольцо с частотой `10 Hz`.
  - В Rust (`openkor-world/src/weather.rs` + `world_emitters.rs`) перенесено **1:1**.

---

## 6. Семейство 5: Морская пена и брызги волн (`MarineParticlePool`)

- **Процедуры**: `MarineParticlePool_Add`, `MarineParticlePool_Render`, `MarineGrid_Allocate` (`src/marine/marine_grid.cpp:126-129`).
- **Условия спавна (`crates/openkor-marine/src/motion.rs`, `vertices.rs`)**:
  1. Пул активен только когда не усечённая (`f64`) амплитуда волны попадает в диапазон **`[1.2, 1.45]`**.
  2. При пересчёте вершины сетки, если высота гребня **`height > 0.95`** и `can_add_particles()`, вызывается `emit_foam_burst` — выбрасывает **17 частиц** (центр + `8` симметричных пар по оси `X`).
- **Параметры и рендер**:
  - Конфигурация по умолчанию (`config.rs`): `particle_capacity = 50` (облаков), `particle_vertices = 120` (точек в каждом облаке), базовый цвет `0x00FFFFFF`.
  - В конструкторе `lifetime = 6000 ms`, но `MarineGrid_Allocate` переопределяет его на **`8000 ms`** и задаёт `floor_z = -0.5`.
  - Геометрия облака (`emit_particle_quad_geometry`): `120` точек (`D3DPT_POINTLIST`, FVF `66`), `7` вызовов 15-битного RNG на вершину, разброс яркости `[0.5, 1.0]`, сжатие по `Z` с коэффициентом `0.25`.
  - Удаление: по `timeGetTime() > expireTick` **или** при падении центра ниже `floor_z` (`-0.5`).
- **Статус в Rust**: `crates/openkor-marine/src/particles.rs` + `crates/openkor-render/src/world_emitters.rs` (`MarineRenderer`) — паритет **1:1**.

---

## 7. Семейство 6: Блики, объёмный свет, огни транспорта/вертолёта, фейдеры и лимиты качества

### 7.1. Трёхслойная система огней автомобиля (`Car_LampShadows`)
В оригинале каждый включённый фонарь машины (фары, стоп-сигналы, фонари заднего хода; **3D-поворотников на кузове в оригинале нет** — `turn_signal` является только стрелкой навигации на HUD!) рисуется тремя независимыми слоями:
1. **Слой 1 — Проекция луча на дорогу (`Fx_Beam`)**:
   - Материалы `effect_Refl32` / `effect_Refl3` (`Reflection`). Проецирует `2` треугольника света на дорожное полотно на дальности до **`30.0 m`** с проверкой препятствий лучами (чтобы свет не проходил сквозь стены).
   - **В `openkor`**: подключено **1:1** (`stage4d-4`/`4d-5`, включая отсечку лучей по вертикальным стенам `clip_headlight_ray_hit` и проекцию на мокрую дорогу днём при `stillness > 0.2`).
2. **Слой 2 — Блики на линзе (`Dust_Puffs` -> `Fx_GlowDraw`)**:
   - Для каждого фонаря (`mat_lg_head`, `mat_lg_stop`, `mat_lg_rvrs`) создаёт **пару** спрайтов:
     - `kind = 0`: вращающийся звёздчатый блик (угол зависит от курса камеры).
     - `kind = 1`: вертикальный наклонный луч (`y ∈ [-2r, +2r]`, наклон по углу `acos(dot(to_cam, cam_fwd))`, полоса UV `u ∈ [0.45, 0.55]`).
   - Альфа ослабляется в тумане линейно от `0.5 * fogStart` до `fogEnd`.
   - **В `openkor`**: подключены оба спрайта (`kind = 0` и `kind = 1`, гейт `fx_q.glare_ext`, `stage4d-5`).
3. **Слой 3 — Объёмный туманный конус (`Car_ScrapeSparks` + `VehGlowTable` + `Spark_Construct` + `Splash_Draw`)**:
   - `VehGlowTable` держит до **`50` активных конусов** (6 плоскостей отсечения: 4 боковых + ближняя + дальняя, режимы `Wide`, `NarrowLong`, `WideAlt`).
   - Внутри конуса спавнятся вращающиеся объёмные частицы: **`30..50` частиц** (`mat_l_noiseHEAD`) для фар и **`5..9` частиц** (`mat_l_noiseSTOP`, `mat_l_noiseRVRS`) для стоп-сигналов и заднего хода; время жизни `2.0 ± 1.5 s`.
   - При отрисовке `Splash_Draw` обрезает каждый из 4 углов квада плоскостями конуса (`clip_segment`) и модулирует альфу по дистанции (`distance_ratio`), с флагом `mt->flags |= 32`.
   - **В `openkor`**: `VehGlowTable` (`crates/openkor-scene/src/effects.rs`) подключён в `live_game.rs` Pass 5.1 (`stage4d-5`) для фар, стоп-сигналов и заднего хода.

### 7.2. Полицейские мигалки, вертолёт и статические фонари карты
- **Полицейские машины**: `CopGlowRed` / `CopGlowBlue` + динамические вращающиеся спотлайты. В `openkor` подключены (`build_police_siren_spotlights`, `build_police_siren_glow_instances`, `build_world_rear_and_siren_glares`).
- **Полицейский вертолёт (`k50`, `CopterManager`)**:
  - Управляет `5` B3D-переключателями: `SearchLightKey` и `StaticLightKey` (`1` ночью вне `6..=21` ч), `BlinkLightKey` (мигающий маячок), `GunLeftKey` / `GunRightKey` (вспышка выстрела, чередуются по перезарядке).
  - Никакого вихря/пыли от несущего винта и никаких 3D-трассеров пуль в оригинале (`v8.0`) нет.
  - В `openkor` (`live_game.rs`) перенесены все 5 переключателей + добавлен синтетический белый блик прожектора.
- **Фонари и огни зданий (`$$DynamicGlow`, `$$StaticGlow`, `Fx_GlareDraw`)**:
  - `Eff_CreateSmokeFor` создаёт коллектор `TwinsCollector0` на **`100` статических огней** (`EffLightItem140`).
  - `Eff_CreateSparks` создаёт пул из **`100` узлов `GlowNode`** (`EffGlow116`, квад `11×11`), привязанных к `__ThatSortNode`.
  - `LampGlows_Draw` поддерживает **10 типов (`0..9`)** фонарных бликов через `Glow_Add` и `Glow_Add2` — комбинируя центральное ядро и до `6` шлейфовых ореолов, с дальностью отсечения `70 m`, `100 m`, `500 m`.
  - **В `openkor`**: подключено **1:1** в `stage4d-4` (`openkor-scene/src/visibility.rs` собирает `$$DynamicGlow`/`$$StaticGlow`, `draw_compile.rs::compute_fx_glare_quad` и `live_game.rs` выводят ореолы уличных фонарей и АЗС).

### 7.3. Фейдеры (`FaderList`) и менеджер 8 источников света (`EffLightMgr`)
- **`FaderList` (`Fader_Start`, `Fader_Step`, `crates/openkor-scene/src/faders.rs`)**:
  - Динамическая точка света `"ThrowLamp"` с отсечкой `strength < 0.05` (`MIN_STRENGTH`), клампом `strength <= 1.0`, цветом `(1.0, 0.941176, 0.745098)` и линейным затуханием `alpha = 1.0 - (now - start) / dur`.
  - В `openkor` подключено **1:1** (`native_host.rs` -> `fader_lights` -> Pass 2 в `live_game.rs`).
- **`EffLightMgr` (`Lights_Choose`, `Cmp4cce30_Desc`, `crates/openkor-scene/src/lighting.rs`)**:
  - Собирает до `255` источников света, ранжирует по типу (направленный / спот / точечный), светимости, дистанции в `XY` (`(1 - len/farClip) * 75`) и приоритету фейдера, после чего активирует **до 8 лучших** источников (ограничение D3D7). Перенесено в `openkor-scene` **1:1**.

### 7.4. Таблица порогов качества (`Effects_FromSettings`)
В оригинале ползунки графики `grf` (`s420`) и детализации `dtl` (`s422`), умноженные на `0.01` (`a = grf/100`, `b = dtl/100`), управляют **23 независимыми переключателями/плотностями** (`g_wq696030..696088`):

| Порог | Переменные `g_wq*` | Назначение (проверено в `effects.cpp`) |
|---|---|---|
| `a > 0 && b > 0` | `696030`, `69604c`, `696068` | Пыль из-под колёс (`Fx_WheelDust`), базовые эффекты, проекции лучей (`Fx_Beam`) |
| `a > 0 && b > 0.2` | `696034`, `696054` | Тени машин (`Fx_CarShadows`) и связанные декали |
| `a > 0.2 && b > 0.2` | `696070` | Пар / дым торможения (`Effect_NewVapor`) |
| `a > 0.2 && b > 0.5` | `696084`, `696088` | Расширенные погодные и световые блики |
| `a > 0.2 && b > 0.8` | `696038`, `69603c`, `696050`, `69607c` | Листья/пыль ветра (`CWindDebris`), объёмные конусы фар (`Car_ScrapeSparks`) |
| `a > 0.5 && b > 0.2` | `696044` | Дополнительные блики / следы |
| `a > 0.5 && b > 0.5` | `696040`, `696060`, `696064`, `696080` | Дорожные брызги дождя (`CDrops`), отражения, максимальные эффекты |
| Непрерывные (`= a`, `= b`, `= 1.0`) | `696048`, `69605c`, `696074`, `696078` (`= a`); `69606c` (`= b`); `696058` (`= 1.0`) | Плотность / вероятности спавна и уровни `Fx_Skid1`/`Fx_Skid2` (`> 0.5`) |

В `openkor` все **23** флага качества подключены через `EffectsQualityTable::from_settings(quality_level, detail_level)` (`stage4d-5`).

---

## 8. Расхождения vs pure-Rust и бэклог полировки

### 8.1. Закрыто в волнах `stage4d-4` — `stage4d-6` (1:1 паритет достигнут)

- **B3D callback-узлы VFX**: `$$DynamicGlow`, `$$StaticGlow`, `$$WeldingSparkles`, `$$People` (с Pass-1 Z-sort, `z_write_enable` и `alpha_test > 15`).
- **3-слойная система фар**: Слой 1 `Fx_Beam` с отсечкой по стенам (`clip_headlight_ray_hit`) и проекцией на мокрый асфальт днём (`stillness > 0.2`), Слой 2 (`kind = 0` + `kind = 1` с гейтом `fx_q.glare_ext`), Слой 3 (`VehGlowTable` для `HEAD`/`STOP`/`RVRS`).
- **Взрывы, пыль и капли**: `BlowProcessTank` (класс `3`), баллистические горящие обломки со шлейфами (`BurningDebrisFx`, `Effect59f070`/`Effect59bb90`), `0.3 s` фонтан капота (`HoodBlowFountainFx`, `Blow_Construct`), палитра `DustColor` (`252..254`) + спираль `Puff_CircleStep` для `WheelDust`, а также `5×5` ARGB4444 маски капель `txr\glass_1.msk`/`glass_2.msk` в `WindscreenRainState`.
- **Наземные декали, осадки и качество**: `build_object_decal` на 3D-мостах/уклонах, тени деревьев `shadtree0`/`shadtree1`, поугловая проекция `trace0`/`trace1`, 4-й пул наземного снега `pb52`, и все 23 флага качества `EffectsQualityTable::from_settings`.

### 8.2. Бэклог полировки после Stage 5 (опциональные улучшения поверх 1:1 паритета)

- После разблокировки FPS (`collect_visible_interpolated`) интерполировать позиции частиц `SparksPool`, `VehicleParticle` и капель дождя на `alpha`, чтобы устранить «ступенчатость» 60 Hz при 120–240 FPS.
- Опциональный (отключаемый в настройках) «Modern VFX» пресет поверх чистого retail-режима: мягкие частицы (depth-fade в WGSL для дыма/тумана/конусов фар), экранная рефракция капель на лобовом стекле, повышенный лимит следов шин (`> 4096`), объёмный конус прожектора вертолёта и расширенные лимиты `CRain`/`CSnow`.
