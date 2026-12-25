use crate::mp_sync::{MultiplayerRaceType, MultiplayerStartConfig};
use crate::pl1_save::{PL1_STREAM_DEV_000, Pl1Profile, Pl1SaveStreams};
use openkor_ai::world::types::StartGameSettings;
use openkor_ai::world::{AiLoadPhase, AiLoadStepResult, AiStartGameStepper};
use openkor_formats::cfbf::OpenMode;
use openkor_formats::wire::truck::KeyBindings376;
use std::sync::Arc;

use super::types::{NativeHostError, RetailStartOptions};
use super::world_host::NativeWorldHost;

/// Request specifying which world mode [`WorldLoadSession`] loads.
#[derive(Debug, Clone)]
pub enum WorldLoadRequest {
    NewGame {
        driver_name: String,
        retail_options: Option<RetailStartOptions>,
    },
    LoadSave {
        profile_path: String,
        save_name_cp1251: Vec<u8>,
    },
    Multiplayer(Box<MultiplayerStartConfig>),
}

/// Typed high-level milestone reported by [`WorldLoadSession`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorldLoadPhase {
    ReadingSave,
    PreparingWorld,
    LoadingRoads,
    LoadingWorldData,
    ComputingRoutes,
    SpawningWorld,
    LoadingTerrain,
    LoadingStartArea,
}

/// Result of advancing [`WorldLoadSession`] by one bounded CPU step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WorldLoadStepOutcome {
    /// More CPU work remains; `(phase, phase_fraction)` describes the *next* pending work.
    Continue {
        phase: WorldLoadPhase,
        phase_fraction: f32,
    },
    /// World load completed (`host.env.world_loaded == true`).
    Done,
}

#[derive(Debug)]
enum PostRoadLoad {
    NewGame {
        driver_name: String,
        jeep_mode: bool,
        reset_ms: f64,
    },
    LoadSave {
        profile_path: String,
        dev: Option<Box<KeyBindings376>>,
        streams: Box<Pl1SaveStreams>,
        reset_ms: f64,
    },
    Mp {
        cfg: Box<MultiplayerStartConfig>,
        reset_ms: f64,
    },
}

#[derive(Debug)]
enum TerrainFinishMode {
    Sp {
        reset_ms: f64,
        saved_env: Option<openkor_formats::wire::truck::Pl1TimeStream>,
    },
    Mp {
        cfg: Box<MultiplayerStartConfig>,
        reset_ms: f64,
    },
}

#[derive(Debug)]
enum StartAreaMode {
    Sp {
        saved_env: Option<openkor_formats::wire::truck::Pl1TimeStream>,
    },
    Mp {
        cfg: Box<MultiplayerStartConfig>,
    },
}

#[derive(Debug)]
enum WorldLoadStage {
    PrepareNew {
        driver_name: String,
        retail_options: Option<RetailStartOptions>,
    },
    ReadSave {
        profile_path: String,
        save_name_cp1251: Vec<u8>,
    },
    PrepareSaved {
        profile_path: String,
        dev: Option<Box<KeyBindings376>>,
        streams: Box<Pl1SaveStreams>,
    },
    PrepareMp {
        cfg: Box<MultiplayerStartConfig>,
    },
    LoadRoads {
        subdir: &'static str,
        post: PostRoadLoad,
    },
    StepAi {
        stepper: AiStartGameStepper,
        err_context: &'static str,
        next: TerrainFinishMode,
    },
    LoadTerrain {
        mode: TerrainFinishMode,
    },
    LoadStartArea {
        mode: StartAreaMode,
    },
    Done,
}

/// Step-driven pure-Rust world loader shared by synchronous [`NativeWorldHost`] methods and
/// interactive `LiveGameSession` loading screens.
#[derive(Debug)]
pub struct WorldLoadSession {
    stage: WorldLoadStage,
}

impl WorldLoadSession {
    /// Creates a new [`WorldLoadSession`] for `request`.
    #[must_use]
    pub fn new(request: WorldLoadRequest) -> Self {
        let stage = match request {
            WorldLoadRequest::NewGame {
                driver_name,
                retail_options,
            } => WorldLoadStage::PrepareNew {
                driver_name,
                retail_options,
            },
            WorldLoadRequest::LoadSave {
                profile_path,
                save_name_cp1251,
            } => WorldLoadStage::ReadSave {
                profile_path,
                save_name_cp1251,
            },
            WorldLoadRequest::Multiplayer(cfg) => WorldLoadStage::PrepareMp { cfg },
        };
        Self { stage }
    }

    /// Returns the exact ordered CPU milestones expected for `request` given `ai_loaded_subdir`.
    #[must_use]
    pub fn expected_phases(
        request: &WorldLoadRequest,
        ai_loaded_subdir: &str,
    ) -> Vec<WorldLoadPhase> {
        let mut phases = Vec::with_capacity(8);
        match request {
            WorldLoadRequest::NewGame { .. } => {
                phases.push(WorldLoadPhase::PreparingWorld);
                if ai_loaded_subdir != "ENV/" {
                    phases.push(WorldLoadPhase::LoadingRoads);
                }
                phases.push(WorldLoadPhase::LoadingWorldData);
                phases.push(WorldLoadPhase::ComputingRoutes);
                phases.push(WorldLoadPhase::SpawningWorld);
            }
            WorldLoadRequest::LoadSave { .. } => {
                phases.push(WorldLoadPhase::ReadingSave);
                phases.push(WorldLoadPhase::PreparingWorld);
                if ai_loaded_subdir != "ENV/" {
                    phases.push(WorldLoadPhase::LoadingRoads);
                }
                phases.push(WorldLoadPhase::LoadingWorldData);
                phases.push(WorldLoadPhase::ComputingRoutes);
                phases.push(WorldLoadPhase::SpawningWorld);
            }
            WorldLoadRequest::Multiplayer(cfg) => {
                phases.push(WorldLoadPhase::PreparingWorld);
                match cfg.race_type {
                    MultiplayerRaceType::Circuit | MultiplayerRaceType::Trial => {
                        if ai_loaded_subdir != cfg.race_type.scene_subdir() {
                            phases.push(WorldLoadPhase::LoadingRoads);
                        }
                        phases.push(WorldLoadPhase::LoadingWorldData);
                        phases.push(WorldLoadPhase::ComputingRoutes);
                        phases.push(WorldLoadPhase::SpawningWorld);
                    }
                    MultiplayerRaceType::Truckball => {}
                }
            }
        }
        phases.push(WorldLoadPhase::LoadingTerrain);
        phases.push(WorldLoadPhase::LoadingStartArea);
        phases
    }

    /// Returns the milestone currently pending execution.
    #[must_use]
    pub fn current_phase(&self) -> WorldLoadPhase {
        match &self.stage {
            WorldLoadStage::ReadSave { .. } => WorldLoadPhase::ReadingSave,
            WorldLoadStage::PrepareNew { .. }
            | WorldLoadStage::PrepareSaved { .. }
            | WorldLoadStage::PrepareMp { .. } => WorldLoadPhase::PreparingWorld,
            WorldLoadStage::LoadRoads { .. } => WorldLoadPhase::LoadingRoads,
            WorldLoadStage::StepAi { stepper, .. } => map_ai_phase(stepper.current_phase()),
            WorldLoadStage::LoadTerrain { .. } => WorldLoadPhase::LoadingTerrain,
            WorldLoadStage::LoadStartArea { .. } | WorldLoadStage::Done => {
                WorldLoadPhase::LoadingStartArea
            }
        }
    }

    /// Returns `true` while stepping incremental AI startup (`mod_*.sch` / `towns_costs`).
    #[must_use]
    pub fn is_in_ai_step(&self) -> bool {
        matches!(self.stage, WorldLoadStage::StepAi { .. })
    }

    /// Runs all remaining phases synchronously to completion (used by headless/sync entrypoints).
    pub fn run_to_completion(&mut self, host: &mut NativeWorldHost) -> Result<(), NativeHostError> {
        loop {
            match self.step(host, usize::MAX)? {
                WorldLoadStepOutcome::Continue { .. } => {}
                WorldLoadStepOutcome::Done => return Ok(()),
            }
        }
    }

    /// Advances world loading by one milestone (or `max_ai_work_items` inside AI startup).
    pub fn step(
        &mut self,
        host: &mut NativeWorldHost,
        max_ai_work_items: usize,
    ) -> Result<WorldLoadStepOutcome, NativeHostError> {
        match core::mem::replace(&mut self.stage, WorldLoadStage::Done) {
            WorldLoadStage::PrepareNew {
                driver_name,
                retail_options,
            } => {
                host.boot_assets()?;
                let jeep_mode = if let Some(opt) = retail_options {
                    host.apply_retail_start_options(
                        opt.arcade,
                        opt.traffic_pct,
                        opt.day_pct,
                        opt.weather_pct,
                    );
                    opt.start_car
                } else {
                    false
                };
                let reset_ms = host.env.clock.frame_now_ms;
                host.unload_world();
                if host.env.ai_loaded_subdir != "ENV/" {
                    self.stage = WorldLoadStage::LoadRoads {
                        subdir: "ENV/",
                        post: PostRoadLoad::NewGame {
                            driver_name,
                            jeep_mode,
                            reset_ms,
                        },
                    };
                    return Ok(WorldLoadStepOutcome::Continue {
                        phase: WorldLoadPhase::LoadingRoads,
                        phase_fraction: 0.0,
                    });
                }
                self.enter_sp_new_ai(host, driver_name, jeep_mode, reset_ms);
                Ok(WorldLoadStepOutcome::Continue {
                    phase: WorldLoadPhase::LoadingWorldData,
                    phase_fraction: 0.0,
                })
            }
            WorldLoadStage::ReadSave {
                profile_path,
                save_name_cp1251,
            } => {
                host.boot_assets()?;
                // Read & validate the profile and save streams BEFORE unloading the active world
                // so a missing profile or save slot (e.g. accidental F9 quickload) never destroys live state.
                let vfs = Arc::clone(&host.env.vfs);
                let prof = Pl1Profile::open(vfs, &profile_path, OpenMode::Read)?;
                let dev = prof
                    .read_device_bindings(PL1_STREAM_DEV_000)?
                    .map(|d| Box::new(d.bindings));
                let streams = prof.load_save_cp1251(&save_name_cp1251)?;
                self.stage = WorldLoadStage::PrepareSaved {
                    profile_path,
                    dev,
                    streams: Box::new(streams),
                };
                Ok(WorldLoadStepOutcome::Continue {
                    phase: WorldLoadPhase::PreparingWorld,
                    phase_fraction: 0.0,
                })
            }
            WorldLoadStage::PrepareSaved {
                profile_path,
                dev,
                streams,
            } => {
                let reset_ms = host.env.clock.frame_now_ms;
                host.unload_world();
                if host.env.ai_loaded_subdir != "ENV/" {
                    self.stage = WorldLoadStage::LoadRoads {
                        subdir: "ENV/",
                        post: PostRoadLoad::LoadSave {
                            profile_path,
                            dev,
                            streams,
                            reset_ms,
                        },
                    };
                    return Ok(WorldLoadStepOutcome::Continue {
                        phase: WorldLoadPhase::LoadingRoads,
                        phase_fraction: 0.0,
                    });
                }
                self.enter_sp_saved_ai(host, &profile_path, dev, *streams, reset_ms)?;
                Ok(WorldLoadStepOutcome::Continue {
                    phase: WorldLoadPhase::LoadingWorldData,
                    phase_fraction: 0.0,
                })
            }
            WorldLoadStage::PrepareMp { cfg } => {
                host.boot_assets()?;
                let reset_ms = host.env.clock.frame_now_ms;
                host.prepare_mp_world_common(&cfg, reset_ms);
                match cfg.race_type {
                    MultiplayerRaceType::Circuit | MultiplayerRaceType::Trial => {
                        let subdir = cfg.race_type.scene_subdir();
                        if host.env.ai_loaded_subdir != subdir {
                            self.stage = WorldLoadStage::LoadRoads {
                                subdir,
                                post: PostRoadLoad::Mp { cfg, reset_ms },
                            };
                            return Ok(WorldLoadStepOutcome::Continue {
                                phase: WorldLoadPhase::LoadingRoads,
                                phase_fraction: 0.0,
                            });
                        }
                        self.enter_mp_ai(host, cfg, reset_ms);
                        Ok(WorldLoadStepOutcome::Continue {
                            phase: WorldLoadPhase::LoadingWorldData,
                            phase_fraction: 0.0,
                        })
                    }
                    MultiplayerRaceType::Truckball => {
                        self.stage = WorldLoadStage::LoadTerrain {
                            mode: TerrainFinishMode::Mp { cfg, reset_ms },
                        };
                        Ok(WorldLoadStepOutcome::Continue {
                            phase: WorldLoadPhase::LoadingTerrain,
                            phase_fraction: 0.0,
                        })
                    }
                }
            }
            WorldLoadStage::LoadRoads { subdir, post } => {
                host.ensure_ai_roads_subdir(subdir)?;
                match post {
                    PostRoadLoad::NewGame {
                        driver_name,
                        jeep_mode,
                        reset_ms,
                    } => {
                        self.enter_sp_new_ai(host, driver_name, jeep_mode, reset_ms);
                    }
                    PostRoadLoad::LoadSave {
                        profile_path,
                        dev,
                        streams,
                        reset_ms,
                    } => {
                        self.enter_sp_saved_ai(host, &profile_path, dev, *streams, reset_ms)?;
                    }
                    PostRoadLoad::Mp { cfg, reset_ms } => {
                        self.enter_mp_ai(host, cfg, reset_ms);
                    }
                }
                Ok(WorldLoadStepOutcome::Continue {
                    phase: WorldLoadPhase::LoadingWorldData,
                    phase_fraction: 0.0,
                })
            }
            WorldLoadStage::StepAi {
                mut stepper,
                err_context,
                next,
            } => {
                let vfs = Arc::clone(&host.env.vfs);
                let res = host.world.with_ai(&mut host.env, |ai, ai_host| {
                    stepper.step(ai, vfs.as_ref(), ai_host, max_ai_work_items)
                });
                match res.map_err(|e| NativeHostError::RoadLoad(format!("{err_context}: {e}")))? {
                    AiLoadStepResult::Continue(p) => {
                        self.stage = WorldLoadStage::StepAi {
                            stepper,
                            err_context,
                            next,
                        };
                        Ok(WorldLoadStepOutcome::Continue {
                            phase: map_ai_phase(p.phase),
                            phase_fraction: p.phase_fraction,
                        })
                    }
                    AiLoadStepResult::Done => {
                        self.stage = WorldLoadStage::LoadTerrain { mode: next };
                        Ok(WorldLoadStepOutcome::Continue {
                            phase: WorldLoadPhase::LoadingTerrain,
                            phase_fraction: 0.0,
                        })
                    }
                }
            }
            WorldLoadStage::LoadTerrain { mode } => {
                let vfs = Arc::clone(&host.env.vfs);
                match mode {
                    TerrainFinishMode::Sp {
                        reset_ms,
                        saved_env,
                    } => {
                        host.load_world_terrain_and_marine(vfs.as_ref(), reset_ms)?;
                        self.stage = WorldLoadStage::LoadStartArea {
                            mode: StartAreaMode::Sp { saved_env },
                        };
                    }
                    TerrainFinishMode::Mp { cfg, reset_ms } => {
                        host.load_mp_terrain(vfs.as_ref(), reset_ms)?;
                        self.stage = WorldLoadStage::LoadStartArea {
                            mode: StartAreaMode::Mp { cfg },
                        };
                    }
                }
                Ok(WorldLoadStepOutcome::Continue {
                    phase: WorldLoadPhase::LoadingStartArea,
                    phase_fraction: 0.0,
                })
            }
            WorldLoadStage::LoadStartArea { mode } => {
                match mode {
                    StartAreaMode::Sp { saved_env } => {
                        host.finish_sp_start_area(saved_env)?;
                    }
                    StartAreaMode::Mp { cfg } => {
                        host.load_mp_start_area_and_finalize(&cfg)?;
                    }
                }
                self.stage = WorldLoadStage::Done;
                Ok(WorldLoadStepOutcome::Done)
            }
            WorldLoadStage::Done => Ok(WorldLoadStepOutcome::Done),
        }
    }

    fn enter_sp_new_ai(
        &mut self,
        host: &mut NativeWorldHost,
        driver_name: String,
        jeep_mode: bool,
        reset_ms: f64,
    ) {
        host.env.clock.world_reset(reset_ms);
        host.env.queue_tick = 0;
        host.init_world_rows_and_budget();
        host.world.core.weather.clear_active_slot();
        host.world.core.weather.clear_world_slot();
        host.register_retail_copter_waypoints(true);

        let settings = StartGameSettings {
            traffic_scale: host.env.traffic_scale,
            human_vehicle_key: None,
            driver_name,
            start_key: 1,
            jeep_mode,
        };
        self.stage = WorldLoadStage::StepAi {
            stepper: AiStartGameStepper::new(None, 0, Some(settings)),
            err_context: "start_game",
            next: TerrainFinishMode::Sp {
                reset_ms,
                saved_env: None,
            },
        };
    }

    fn enter_sp_saved_ai(
        &mut self,
        host: &mut NativeWorldHost,
        profile_path: &str,
        dev: Option<Box<KeyBindings376>>,
        mut streams: Pl1SaveStreams,
        reset_ms: f64,
    ) -> Result<(), NativeHostError> {
        let remap_warnings = crate::mod_vehicles::remap_loaded_save_mod_vehicles(
            &mut streams,
            &host.world.core.catalog,
            &host.mod_vehicles,
            &host.world.ai,
        );
        host.mod_vehicles.warnings.extend(remap_warnings);
        host.env.clock.world_reset(reset_ms);
        host.env.queue_tick = 0;
        host.env.input.apply_loaded_bindings(dev.map(|d| *d));
        host.init_world_rows_and_budget();
        host.world.core.weather.clear_active_slot();
        host.world.core.weather.clear_world_slot();
        host.env.game_state = streams.stat;
        host.env.input.full_sim_enabled = streams.stat.shell_mode == 0;
        host.register_retail_copter_waypoints(false);
        let _ = host.env.resources.merge_from(&streams.resources)?;

        let driver_name = profile_path
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or("DRIVER")
            .trim_end_matches(".pl1")
            .trim_end_matches(".PL1")
            .to_owned();
        let settings = StartGameSettings {
            traffic_scale: host.env.traffic_scale,
            human_vehicle_key: None,
            driver_name,
            start_key: 1,
            jeep_mode: false,
        };
        self.stage = WorldLoadStage::StepAi {
            stepper: AiStartGameStepper::new(Some(streams.xai_bytes), 0, Some(settings)),
            err_context: "start_game(saved)",
            next: TerrainFinishMode::Sp {
                reset_ms,
                saved_env: Some(streams.env),
            },
        };
        Ok(())
    }

    fn enter_mp_ai(
        &mut self,
        host: &mut NativeWorldHost,
        cfg: Box<MultiplayerStartConfig>,
        reset_ms: f64,
    ) {
        let start_flags = if cfg.is_host { 3 } else { 1 };
        let settings = host.build_mp_start_settings(&cfg);
        self.stage = WorldLoadStage::StepAi {
            stepper: AiStartGameStepper::new(None, start_flags, Some(settings)),
            err_context: "mp start_game",
            next: TerrainFinishMode::Mp { cfg, reset_ms },
        };
    }
}

const fn map_ai_phase(phase: AiLoadPhase) -> WorldLoadPhase {
    match phase {
        AiLoadPhase::LoadingWorldData => WorldLoadPhase::LoadingWorldData,
        AiLoadPhase::ComputingRoutes => WorldLoadPhase::ComputingRoutes,
        AiLoadPhase::SpawningWorld => WorldLoadPhase::SpawningWorld,
    }
}
