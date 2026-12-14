//! 多客户端背景轮播状态机、裁剪结果缓存与全休眠省电调度。

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use rand::RngExt;
use smart_background_protocol::{ServerEvent, ViewportSize};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::time::{Instant, sleep_until};
use tracing::{debug, info, warn};

use crate::config::AppConfig;
use crate::gallery::{collect_images, probe_oriented_dimensions};
use crate::vision::{VisualDetector, VisualRegion, crop_for_viewport};

const MAX_CACHE_ENTRIES: usize = 128;

#[derive(Debug, Clone)]
pub struct WelcomeInfo {
    pub model_ready: bool,
    pub image_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CacheKey {
    path: PathBuf,
    viewport: ViewportSize,
    debug: bool,
}

#[derive(Debug, Clone)]
struct CurrentSlot {
    generation: u64,
    path: PathBuf,
    image_size: (u32, u32),
}

struct ClientSession {
    viewport: ViewportSize,
    debug: bool,
    suspended: bool,
    tx: mpsc::Sender<ServerEvent>,
}

enum CarouselCmd {
    RegisterClient {
        id: u64,
        viewport: ViewportSize,
        debug: bool,
        tx: mpsc::Sender<ServerEvent>,
        reply: oneshot::Sender<WelcomeInfo>,
    },
    UnregisterClient {
        id: u64,
    },
    UpdateViewport {
        id: u64,
        viewport: ViewportSize,
    },
    SetDebugOverlay {
        id: u64,
        enabled: bool,
    },
    SetSuspended {
        id: u64,
        suspended: bool,
    },
    NextBackground,
    ReloadGallery,
    DetectionFinished {
        generation: u64,
        key: CacheKey,
        region: VisualRegion,
    },
}

/// 线程安全的轮播调度句柄，供 Named Pipe 会话并发投递命令。
#[derive(Clone)]
pub struct CarouselHandle {
    tx: mpsc::Sender<CarouselCmd>,
}

impl CarouselHandle {
    pub async fn register_client(
        &self,
        id: u64,
        viewport: ViewportSize,
        debug: bool,
        event_tx: mpsc::Sender<ServerEvent>,
    ) -> Option<WelcomeInfo> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send(CarouselCmd::RegisterClient {
                id,
                viewport: viewport.normalized(),
                debug,
                tx: event_tx,
                reply: reply_tx,
            })
            .await
            .ok()?;
        reply_rx.await.ok()
    }

    pub async fn unregister_client(&self, id: u64) {
        let _ = self.tx.send(CarouselCmd::UnregisterClient { id }).await;
    }

    pub async fn update_viewport(&self, id: u64, viewport: ViewportSize) {
        let _ = self
            .tx
            .send(CarouselCmd::UpdateViewport {
                id,
                viewport: viewport.normalized(),
            })
            .await;
    }

    pub async fn set_debug_overlay(&self, id: u64, enabled: bool) {
        let _ = self
            .tx
            .send(CarouselCmd::SetDebugOverlay { id, enabled })
            .await;
    }

    pub async fn set_suspended(&self, id: u64, suspended: bool) {
        let _ = self
            .tx
            .send(CarouselCmd::SetSuspended { id, suspended })
            .await;
    }

    pub async fn next_background(&self) {
        let _ = self.tx.send(CarouselCmd::NextBackground).await;
    }

    pub async fn reload_gallery(&self) {
        let _ = self.tx.send(CarouselCmd::ReloadGallery).await;
    }
}

/// 启动后台轮播调度协程并返回句柄。
pub fn spawn_carousel(
    config: AppConfig,
    detector: Arc<dyn VisualDetector>,
    shutdown_rx: watch::Receiver<bool>,
) -> CarouselHandle {
    let (tx, rx) = mpsc::channel(128);
    let handle = CarouselHandle { tx: tx.clone() };
    tokio::spawn(run_carousel_actor(config, detector, tx, rx, shutdown_rx));
    handle
}

struct CarouselActor {
    config: AppConfig,
    detector: Arc<dyn VisualDetector>,
    self_tx: mpsc::Sender<CarouselCmd>,
    images: Vec<PathBuf>,
    generation: u64,
    current: Option<CurrentSlot>,
    clients: HashMap<u64, ClientSession>,
    cache: HashMap<CacheKey, VisualRegion>,
    in_flight: HashSet<(u64, CacheKey)>,
    next_rotation: Option<Instant>,
}

async fn run_carousel_actor(
    config: AppConfig,
    detector: Arc<dyn VisualDetector>,
    self_tx: mpsc::Sender<CarouselCmd>,
    mut rx: mpsc::Receiver<CarouselCmd>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let images = collect_images(&config);
    info!(
        "背景轮播状态机已初始化：图库 {} 张，视觉后端 {}，轮换间隔 {} 秒",
        images.len(),
        detector.name(),
        config.effective_rotation_secs()
    );

    let mut actor = CarouselActor {
        config,
        detector,
        self_tx,
        images,
        generation: 0,
        current: None,
        clients: HashMap::new(),
        cache: HashMap::new(),
        in_flight: HashSet::new(),
        next_rotation: None,
    };

    loop {
        if *shutdown_rx.borrow() {
            break;
        }

        match actor.next_rotation {
            Some(deadline) => {
                tokio::select! {
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    _ = sleep_until(deadline) => {
                        actor.handle_rotation_tick();
                    }
                    maybe_cmd = rx.recv() => {
                        let Some(cmd) = maybe_cmd else { break };
                        actor.handle_command(cmd);
                    }
                }
            }
            None => {
                tokio::select! {
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    maybe_cmd = rx.recv() => {
                        let Some(cmd) = maybe_cmd else { break };
                        actor.handle_command(cmd);
                    }
                }
            }
        }
    }

    info!("背景轮播状态机已退出");
}

impl CarouselActor {
    fn active_client_count(&self) -> usize {
        self.clients
            .values()
            .filter(|client| !client.suspended)
            .count()
    }

    fn rotation_duration(&self) -> Duration {
        Duration::from_secs(self.config.effective_rotation_secs())
    }

    fn sync_rotation_schedule(&mut self) {
        if self.active_client_count() > 0 && self.images.len() > 1 {
            if self.next_rotation.is_none() {
                self.next_rotation = Some(Instant::now() + self.rotation_duration());
                debug!("活跃客户端恢复，已启动背景自动轮换定时器");
            }
        } else if self.next_rotation.take().is_some() {
            debug!("当前无活跃客户端或图库不足两张，背景自动轮换已暂停待机");
        }
    }

    fn handle_rotation_tick(&mut self) {
        if self.active_client_count() == 0 || self.images.len() <= 1 {
            self.next_rotation = None;
            return;
        }
        self.switch_to_random_image();
        self.next_rotation = Some(Instant::now() + self.rotation_duration());
    }

    fn handle_command(&mut self, cmd: CarouselCmd) {
        match cmd {
            CarouselCmd::RegisterClient {
                id,
                viewport,
                debug,
                tx,
                reply,
            } => {
                let info = WelcomeInfo {
                    model_ready: self.detector.is_model_ready(),
                    image_count: self.images.len(),
                };
                let _ = reply.send(info);
                self.clients.insert(
                    id,
                    ClientSession {
                        viewport,
                        debug,
                        suspended: false,
                        tx,
                    },
                );
                info!(
                    "客户端 #{id} 已连接，当前在线客户端 {} 个",
                    self.clients.len()
                );
                if self.current.is_none() && !self.images.is_empty() {
                    self.switch_to_random_image();
                } else {
                    self.push_current_to_client(id);
                }
                self.sync_rotation_schedule();
            }
            CarouselCmd::UnregisterClient { id } => {
                if self.clients.remove(&id).is_some() {
                    info!(
                        "客户端 #{id} 已断开，当前在线客户端 {} 个",
                        self.clients.len()
                    );
                }
                self.sync_rotation_schedule();
            }
            CarouselCmd::UpdateViewport { id, viewport } => {
                if let Some(client) = self.clients.get_mut(&id) {
                    if client.viewport == viewport {
                        return;
                    }
                    client.viewport = viewport;
                    if !client.suspended {
                        self.push_current_to_client(id);
                    }
                }
            }
            CarouselCmd::SetDebugOverlay { id, enabled } => {
                if let Some(client) = self.clients.get_mut(&id) {
                    if client.debug == enabled {
                        return;
                    }
                    client.debug = enabled;
                    if !client.suspended {
                        self.push_current_to_client(id);
                    }
                }
            }
            CarouselCmd::SetSuspended { id, suspended } => {
                let mut woke_up = false;
                if let Some(client) = self.clients.get_mut(&id)
                    && client.suspended != suspended
                {
                    client.suspended = suspended;
                    woke_up = !suspended;
                }
                if woke_up {
                    self.push_current_to_client(id);
                }
                self.sync_rotation_schedule();
            }
            CarouselCmd::NextBackground => {
                if self.images.is_empty() {
                    self.broadcast_cleared();
                    return;
                }
                self.switch_to_random_image();
                if self.active_client_count() > 0 && self.images.len() > 1 {
                    self.next_rotation = Some(Instant::now() + self.rotation_duration());
                }
            }
            CarouselCmd::ReloadGallery => {
                self.reload_gallery();
            }
            CarouselCmd::DetectionFinished {
                generation,
                key,
                region,
            } => {
                self.in_flight.remove(&(generation, key.clone()));
                if self.cache.len() >= MAX_CACHE_ENTRIES {
                    self.cache.clear();
                }
                self.cache.insert(key.clone(), region.clone());

                let Some(current) = &self.current else {
                    return;
                };
                if current.generation != generation || current.path != key.path {
                    return;
                }

                let target_ids: Vec<u64> = self
                    .clients
                    .iter()
                    .filter(|(_, client)| {
                        !client.suspended
                            && client.viewport == key.viewport
                            && client.debug == key.debug
                    })
                    .map(|(id, _)| *id)
                    .collect();
                for id in target_ids {
                    self.send_slot_with_region(id, current.clone(), &region);
                }
            }
        }
    }

    fn reload_gallery(&mut self) {
        self.images = collect_images(&self.config);
        self.cache.clear();
        self.in_flight.clear();
        info!("已重新扫描背景图库：{} 张", self.images.len());

        if self.images.is_empty() {
            self.current = None;
            self.broadcast_cleared();
            self.sync_rotation_schedule();
            return;
        }

        let keep_current = self
            .current
            .as_ref()
            .is_some_and(|slot| self.images.iter().any(|path| path == &slot.path));
        if !keep_current {
            self.switch_to_random_image();
        }
        self.sync_rotation_schedule();
    }

    fn switch_to_random_image(&mut self) {
        if self.images.is_empty() {
            self.current = None;
            self.broadcast_cleared();
            return;
        }

        let current_path = self.current.as_ref().map(|slot| slot.path.clone());
        let mut rng = rand::rng();
        let total = self.images.len();
        let start = rng.random_range(0..total);

        for offset in 0..total {
            let candidate = &self.images[(start + offset) % total];
            if total > 1 && current_path.as_ref() == Some(candidate) {
                continue;
            }
            match probe_oriented_dimensions(candidate) {
                Ok(image_size) if image_size.0 > 0 && image_size.1 > 0 => {
                    self.generation += 1;
                    self.current = Some(CurrentSlot {
                        generation: self.generation,
                        path: candidate.clone(),
                        image_size,
                    });
                    let ids: Vec<u64> = self
                        .clients
                        .iter()
                        .filter(|(_, client)| !client.suspended)
                        .map(|(id, _)| *id)
                        .collect();
                    for id in ids {
                        self.push_current_to_client(id);
                    }
                    return;
                }
                Ok(_) => warn!("跳过尺寸为 0 的背景图：{}", candidate.display()),
                Err(error) => warn!("跳过无法读取的背景图：{}：{error:#}", candidate.display()),
            }
        }

        warn!("当前图库中没有可解码的背景图片");
        self.current = None;
        self.broadcast_cleared();
    }

    fn push_current_to_client(&mut self, id: u64) {
        let Some(client) = self.clients.get(&id) else {
            return;
        };
        let viewport = client.viewport;
        let debug = client.debug;

        let Some(slot) = self.current.clone() else {
            let _ = client.tx.try_send(ServerEvent::Cleared);
            return;
        };

        let key = CacheKey {
            path: slot.path.clone(),
            viewport,
            debug,
        };
        if let Some(cached) = self.cache.get(&key).cloned() {
            self.send_slot_with_region(id, slot, &cached);
            return;
        }

        // 先即时下发图心回退帧保证零阻塞，同时派发后台检测完成后同代补推精准裁剪框。
        let fallback = VisualRegion::empty(slot.image_size, "后台正在计算视觉焦点……");
        self.send_slot_with_region(id, slot.clone(), &fallback);
        self.request_detection(slot, key);
    }

    fn request_detection(&mut self, slot: CurrentSlot, key: CacheKey) {
        if !self.in_flight.insert((slot.generation, key.clone())) {
            return;
        }
        let detector = Arc::clone(&self.detector);
        let tx = self.self_tx.clone();
        let path = slot.path;
        let image_size = slot.image_size;
        let generation = slot.generation;
        tokio::spawn(async move {
            let key_for_worker = key.clone();
            let region = tokio::task::spawn_blocking(move || {
                detector.detect(
                    &path,
                    image_size,
                    key_for_worker.viewport,
                    key_for_worker.debug,
                )
            })
            .await
            .unwrap_or_else(|_| VisualRegion::empty(image_size, "视觉检测任务异常中止"));

            let _ = tx
                .send(CarouselCmd::DetectionFinished {
                    generation,
                    key,
                    region,
                })
                .await;
        });
    }

    fn send_slot_with_region(&self, id: u64, slot: CurrentSlot, region: &VisualRegion) {
        let Some(client) = self.clients.get(&id) else {
            return;
        };
        let actual_size = if region.image_size.0 > 0 && region.image_size.1 > 0 {
            region.image_size
        } else {
            slot.image_size
        };
        let crop = crop_for_viewport(actual_size, region, client.viewport);
        let event = ServerEvent::BackgroundUpdated {
            generation: slot.generation,
            path: slot.path,
            image_size: actual_size,
            crop,
            debug_overlay_png: if client.debug {
                region.debug_overlay_png.clone()
            } else {
                None
            },
            debug_status: region.debug_status.clone(),
        };
        let _ = client.tx.try_send(event);
    }

    fn broadcast_cleared(&self) {
        for client in self.clients.values() {
            let _ = client.tx.try_send(ServerEvent::Cleared);
        }
    }
}
