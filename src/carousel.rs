//! 多客户端背景轮播状态机、裁剪结果缓存与全休眠省电调度。

use lru::LruCache;
use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use rand::RngExt;
use smart_background_protocol::{ServerEvent, ViewportSize};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::time::{Instant, sleep_until};
use tracing::{debug, info, warn};

use crate::config::AppConfig;
use crate::gallery::{ImageKey, collect_images, probe_oriented_dimensions};
use crate::vision::{VisualDetector, VisualRegion, crop_for_viewport};

const MAX_CACHE_ENTRIES: usize = 128;

#[derive(Debug, Clone)]
pub struct WelcomeInfo {
    pub model_ready: bool,
    pub image_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct CacheKey {
    image: ImageKey,
    viewport: ViewportSize,
    debug: bool,
}

#[derive(Debug, Clone)]
struct CurrentSlot {
    generation: u64,
    image: ImageKey,
    image_size: (u32, u32),
}

struct ClientSession {
    viewport: ViewportSize,
    debug: bool,
    suspended: bool,
    last_generation: Option<u64>,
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
    spawn_carousel_with_loader(config, move |_| detector, shutdown_rx)
}

/// 先返回管道所需的句柄，等模型和图库均就绪后再处理排队的注册请求。
pub fn spawn_carousel_with_loader(
    config: AppConfig,
    load_detector: impl FnOnce(&AppConfig) -> Arc<dyn VisualDetector> + Send + 'static,
    shutdown_rx: watch::Receiver<bool>,
) -> CarouselHandle {
    let (tx, rx) = mpsc::channel(128);
    let handle = CarouselHandle { tx: tx.clone() };
    tokio::spawn(run_carousel_actor(
        config,
        load_detector,
        tx,
        rx,
        shutdown_rx,
    ));
    handle
}

struct CarouselActor {
    config: AppConfig,
    detector: Arc<dyn VisualDetector>,
    self_tx: mpsc::Sender<CarouselCmd>,
    images: Vec<PathBuf>,
    generation: u64,
    current: Option<CurrentSlot>,
    next: Option<CurrentSlot>,
    clients: HashMap<u64, ClientSession>,
    cache: LruCache<CacheKey, Arc<VisualRegion>>,
    in_flight: HashSet<(u64, CacheKey)>,
    next_rotation: Option<Instant>,
}

async fn run_carousel_actor(
    config: AppConfig,
    load_detector: impl FnOnce(&AppConfig) -> Arc<dyn VisualDetector> + Send + 'static,
    self_tx: mpsc::Sender<CarouselCmd>,
    mut rx: mpsc::Receiver<CarouselCmd>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let detector_config = config.clone();
    let gallery_config = config.clone();
    let (detector, images) = tokio::join!(
        tokio::task::spawn_blocking(move || load_detector(&detector_config)),
        tokio::task::spawn_blocking(move || collect_images(&gallery_config)),
    );
    let detector = detector.unwrap_or_else(|error| {
        warn!("视觉引擎初始化任务异常，回退显著性检测：{error}");
        Arc::new(crate::vision::SaliencyDetector)
    });
    let images = images.unwrap_or_else(|error| {
        warn!("图库初始化任务异常，使用空图库：{error}");
        Vec::new()
    });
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
        next: None,
        clients: HashMap::new(),
        cache: LruCache::new(NonZeroUsize::new(MAX_CACHE_ENTRIES).unwrap()),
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
        self.prefetch_next();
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
                        last_generation: None,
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
                if !self
                    .current
                    .iter()
                    .chain(self.next.iter())
                    .any(|slot| slot.generation == generation && slot.image == key.image)
                {
                    return;
                }
                let region = Arc::new(region);
                self.cache.put(key.clone(), Arc::clone(&region));

                let Some(current) = self.current.clone() else {
                    return;
                };
                if current.generation != generation || current.image != key.image {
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
        self.prefetch_next();
    }

    fn reload_gallery(&mut self) {
        self.images = collect_images(&self.config);
        self.next = None;
        self.cache.clear();
        self.in_flight.clear();
        info!("已重新扫描背景图库：{} 张", self.images.len());

        if self.images.is_empty() {
            self.current = None;
            self.broadcast_cleared();
            self.sync_rotation_schedule();
            return;
        }

        let keep_current = self.current.as_ref().is_some_and(|slot| {
            self.images
                .iter()
                .any(|path| std::path::absolute(path).is_ok_and(|p| p == slot.image.path))
                && ImageKey::read(&slot.image.path).as_ref().ok() == Some(&slot.image)
        });
        if !keep_current {
            self.current = None;
            self.switch_to_random_image();
        }
        self.sync_rotation_schedule();
    }

    fn pick_next(&self) -> Option<CurrentSlot> {
        let total = self.images.len();
        if total == 0 {
            return None;
        }
        let start = rand::rng().random_range(0..total);
        for offset in 0..total {
            let path = &self.images[(start + offset) % total];
            let Ok(image) = ImageKey::read(path) else {
                continue;
            };
            if total > 1
                && self
                    .current
                    .as_ref()
                    .is_some_and(|slot| slot.image.path == image.path)
            {
                continue;
            }
            match probe_oriented_dimensions(path) {
                Ok(image_size) if image_size.0 > 0 && image_size.1 > 0 => {
                    return Some(CurrentSlot {
                        generation: self.generation + 1,
                        image,
                        image_size,
                    });
                }
                Ok(_) => warn!("跳过尺寸为 0 的背景图：{}", path.display()),
                Err(error) => warn!("跳过无法读取的背景图：{}：{error:#}", path.display()),
            }
        }
        None
    }

    fn prefetch_next(&mut self) {
        if self.next_rotation.is_none()
            || self.current.is_none()
            || self
                .in_flight
                .iter()
                .any(|(generation, _)| *generation == self.generation)
        {
            return;
        }
        if self.next.is_none() {
            self.next = self.pick_next();
        }
        let Some(slot) = self.next.clone() else {
            return;
        };
        let keys: HashSet<_> = self
            .clients
            .values()
            .filter(|client| !client.suspended)
            .map(|client| CacheKey {
                image: slot.image.clone(),
                viewport: client.viewport,
                debug: client.debug,
            })
            .collect();
        for key in keys {
            if !self.cache.contains(&key) {
                self.request_detection(slot.clone(), key);
            }
        }
    }

    fn switch_to_random_image(&mut self) {
        let next = self
            .next
            .take()
            .filter(|slot| ImageKey::read(&slot.image.path).as_ref().ok() == Some(&slot.image))
            .or_else(|| self.pick_next());
        let Some(slot) = next else {
            warn!("当前图库中没有可解码的背景图片");
            self.current = None;
            self.broadcast_cleared();
            return;
        };
        self.generation = slot.generation;
        self.current = Some(slot);
        let ids: Vec<u64> = self
            .clients
            .iter()
            .filter(|(_, client)| !client.suspended)
            .map(|(id, _)| *id)
            .collect();
        for id in ids {
            self.push_current_to_client(id);
        }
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
            image: slot.image.clone(),
            viewport,
            debug,
        };
        if let Some(cached) = self.cache.get(&key).cloned() {
            self.send_slot_with_region(id, slot, &cached);
            return;
        }

        // 同图缩放或开关线框时保留上一帧，避免短暂跳回图心。
        if client.last_generation != Some(slot.generation) {
            let fallback = VisualRegion::empty(slot.image_size, "后台正在计算视觉焦点……");
            self.send_slot_with_region(id, slot.clone(), &fallback);
        }
        self.request_detection(slot, key);
    }

    fn request_detection(&mut self, slot: CurrentSlot, key: CacheKey) {
        if !self.in_flight.insert((slot.generation, key.clone())) {
            return;
        }
        let detector = Arc::clone(&self.detector);
        let tx = self.self_tx.clone();
        let path = slot.image.path;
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

    fn send_slot_with_region(&mut self, id: u64, slot: CurrentSlot, region: &VisualRegion) {
        let Some(client) = self.clients.get_mut(&id) else {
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
            path: slot.image.path,
            image_size: actual_size,
            crop,
            debug_overlay_png: if client.debug {
                region.debug_overlay_png.clone()
            } else {
                None
            },
            debug_status: region.debug_status.clone(),
        };
        if client.tx.try_send(event).is_ok() {
            client.last_generation = Some(slot.generation);
        }
    }

    fn broadcast_cleared(&self) {
        for client in self.clients.values() {
            let _ = client.tx.try_send(ServerEvent::Cleared);
        }
    }
}
