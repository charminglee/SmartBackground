//! Windows 命名管道多客户端服务端（首实例单例锁 ＋ 全双工二进制帧会话）。

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use smart_background_protocol::async_io::{read_frame, write_frame};
use smart_background_protocol::{ClientMsg, PROTOCOL_VERSION, ServerEvent};
use tokio::net::windows::named_pipe::{NamedPipeServer, ServerOptions};
use tokio::sync::{Notify, mpsc, watch};
use tracing::{debug, info, warn};

use crate::carousel::CarouselHandle;

static NEXT_CLIENT_ID: AtomicU64 = AtomicU64::new(1);

/// 启动 Windows 命名管道监听循环，直至 `shutdown_rx` 变为 `true` 或触发空闲退出。
pub async fn serve_named_pipe(
    pipe_name: String,
    carousel: CarouselHandle,
    mut shutdown_rx: watch::Receiver<bool>,
    idle_exit_secs: Option<u64>,
) -> Result<()> {
    // 首个管道实例启用 first_pipe_instance，防止同名后台服务重复启动。
    let mut server = match ServerOptions::new()
        .first_pipe_instance(true)
        .create(&pipe_name)
    {
        Ok(instance) => instance,
        Err(error) => {
            bail!("无法创建命名管道 {pipe_name}（可能已有 SmartBackground 实例正在运行）：{error}");
        }
    };
    info!("命名管道服务端已就绪：{pipe_name}");

    let active_clients = Arc::new(AtomicUsize::new(0));
    let activity_notify = Arc::new(Notify::new());
    let idle_duration = idle_exit_secs.filter(|&s| s > 0).map(Duration::from_secs);

    loop {
        let idle_sleep = async {
            if let Some(limit) = idle_duration {
                loop {
                    if active_clients.load(Ordering::Acquire) == 0 {
                        tokio::select! {
                            _ = tokio::time::sleep(limit) => {
                                if active_clients.load(Ordering::Acquire) == 0 {
                                    return;
                                }
                            }
                            _ = activity_notify.notified() => {}
                        }
                    } else {
                        activity_notify.notified().await;
                    }
                }
            } else {
                std::future::pending::<()>().await;
            }
        };

        let connected = tokio::select! {
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    break;
                }
                continue;
            }
            _ = idle_sleep => {
                info!(
                    "所有客户端已断开且空闲超过 {} 秒，服务自动退出",
                    idle_exit_secs.unwrap_or(0)
                );
                break;
            }
            result = server.connect() => result,
        };

        if let Err(error) = connected {
            warn!("命名管道接受连接失败：{error}");
            continue;
        }

        let active_pipe = server;
        let client_id = NEXT_CLIENT_ID.fetch_add(1, Ordering::Relaxed);
        let client_carousel = carousel.clone();
        let client_shutdown = shutdown_rx.clone();
        let clients_counter = Arc::clone(&active_clients);
        let clients_notify = Arc::clone(&activity_notify);
        clients_counter.fetch_add(1, Ordering::AcqRel);
        clients_notify.notify_waiters();
        tokio::spawn(async move {
            handle_client(client_id, active_pipe, client_carousel, client_shutdown).await;
            clients_counter.fetch_sub(1, Ordering::AcqRel);
            clients_notify.notify_waiters();
        });

        // 立刻创建下一个待命实例以承接并发客户端连接。
        server = ServerOptions::new()
            .create(&pipe_name)
            .with_context(|| format!("创建后续命名管道实例失败：{pipe_name}"))?;
    }

    info!("命名管道服务端已停止监听：{pipe_name}");
    Ok(())
}

async fn handle_client(
    client_id: u64,
    pipe: NamedPipeServer,
    carousel: CarouselHandle,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    let (mut reader, mut writer) = tokio::io::split(pipe);

    let first_msg: Option<ClientMsg> = match read_frame(&mut reader).await {
        Ok(msg) => msg,
        Err(error) => {
            debug!("客户端 #{client_id} 握手读取失败：{error}");
            return;
        }
    };

    let (viewport, debug) = match first_msg {
        Some(ClientMsg::Hello {
            protocol_version,
            viewport,
            debug,
        }) => {
            if protocol_version != PROTOCOL_VERSION {
                let message = format!(
                    "协议版本不兼容：客户端版本 {protocol_version}，服务端版本 {PROTOCOL_VERSION}"
                );
                warn!("客户端 #{client_id} {message}");
                let _ = write_frame(&mut writer, &ServerEvent::Error { message }).await;
                return;
            }
            (viewport, debug)
        }
        Some(_) => {
            let _ = write_frame(
                &mut writer,
                &ServerEvent::Error {
                    message: "首帧必须发送 ClientMsg::Hello 进行握手".to_string(),
                },
            )
            .await;
            return;
        }
        None => return,
    };

    let (event_tx, mut event_rx) = mpsc::channel::<ServerEvent>(32);
    let Some(welcome) = carousel
        .register_client(client_id, viewport, debug, event_tx)
        .await
    else {
        return;
    };

    if let Err(error) = write_frame(
        &mut writer,
        &ServerEvent::Welcome {
            protocol_version: PROTOCOL_VERSION,
            model_ready: welcome.model_ready,
            image_count: welcome.image_count,
        },
    )
    .await
    {
        debug!("客户端 #{client_id} 发送 Welcome 失败：{error}");
        carousel.unregister_client(client_id).await;
        return;
    }

    let writer_shutdown = shutdown_rx.clone();
    let writer_task = tokio::spawn(async move {
        let mut shutdown = writer_shutdown;
        loop {
            tokio::select! {
                _ = shutdown.changed() => {
                    if *shutdown.borrow() {
                        break;
                    }
                }
                maybe_event = event_rx.recv() => {
                    let Some(event) = maybe_event else { break };
                    if let Err(error) = write_frame(&mut writer, &event).await {
                        debug!("客户端 #{client_id} 写入事件失败：{error}");
                        break;
                    }
                }
            }
        }
    });

    loop {
        let next_msg = tokio::select! {
            _ = shutdown_rx.changed() => {
                if *shutdown_rx.borrow() {
                    break;
                }
                continue;
            }
            res = read_frame::<_, ClientMsg>(&mut reader) => res,
        };

        match next_msg {
            Ok(Some(ClientMsg::Hello { .. })) => {
                debug!("客户端 #{client_id} 重复发送 Hello，已忽略");
            }
            Ok(Some(ClientMsg::UpdateViewport(size))) => {
                carousel.update_viewport(client_id, size).await;
            }
            Ok(Some(ClientMsg::NextBackground)) => {
                carousel.next_background().await;
            }
            Ok(Some(ClientMsg::SetDebugOverlay { enabled })) => {
                carousel.set_debug_overlay(client_id, enabled).await;
            }
            Ok(Some(ClientMsg::SetSuspended { suspended })) => {
                carousel.set_suspended(client_id, suspended).await;
            }
            Ok(Some(ClientMsg::ReloadGallery)) => {
                carousel.reload_gallery().await;
            }
            Ok(None) => break,
            Err(error) => {
                debug!("客户端 #{client_id} 读取消息失败：{error}");
                break;
            }
        }
    }

    carousel.unregister_client(client_id).await;
    writer_task.abort();
}
