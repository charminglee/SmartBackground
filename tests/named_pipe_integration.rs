//! Windows 命名管道多客户端通信、切图、缩放、调试线框与休眠集成测试。

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use image::{ImageBuffer, Rgb};
use smart_background::carousel::{spawn_carousel, spawn_carousel_with_loader};
use smart_background::config::AppConfig;
use smart_background::ipc_server::serve_named_pipe;
use smart_background::vision::SaliencyDetector;
use smart_background_protocol::async_io::{read_frame, write_frame};
use smart_background_protocol::{ClientMsg, PROTOCOL_VERSION, ServerEvent, ViewportSize};
use tokio::net::windows::named_pipe::ClientOptions;
use tokio::sync::watch;
use tokio::time::timeout;

fn create_test_image(path: &Path, width: u32, height: u32, focus_on_right: bool) {
    let mut img = ImageBuffer::from_pixel(width, height, Rgb([24u8, 24, 24]));
    let x_range = if focus_on_right {
        (width * 6 / 10)..(width * 9 / 10)
    } else {
        (width / 10)..(width * 4 / 10)
    };
    for y in (height / 5)..(height * 4 / 5) {
        for x in x_range.clone() {
            let color = if (x + y) % 2 == 0 {
                Rgb([240, 60, 50])
            } else {
                Rgb([255, 220, 90])
            };
            img.put_pixel(x, y, color);
        }
    }
    img.save(path).unwrap();
}

async fn connect_pipe_with_retry(
    pipe_name: &str,
) -> tokio::net::windows::named_pipe::NamedPipeClient {
    for _ in 0..40 {
        if let Ok(client) = ClientOptions::new().open(pipe_name) {
            return client;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    panic!("无法连接到测试命名管道：{pipe_name}");
}

#[tokio::test]
async fn end_to_end_named_pipe_handshake_next_viewport_debug_and_suspend() {
    let temp = tempfile::tempdir().unwrap();
    let img_dir = temp.path().join("1");
    std::fs::create_dir_all(&img_dir).unwrap();
    create_test_image(&img_dir.join("first.png"), 320, 160, true);
    create_test_image(&img_dir.join("second.png"), 320, 160, false);

    let pipe_name = format!(r"\\.\pipe\smart-background-test-{}", std::process::id());
    let config = AppConfig {
        images_dir: Some(temp.path().to_path_buf()),
        rotation_interval_secs: 60,
        pipe_name: pipe_name.clone(),
        ..AppConfig::default()
    };

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
    let carousel = spawn_carousel_with_loader(
        config,
        move |_| {
            ready_rx.blocking_recv().unwrap();
            Arc::new(SaliencyDetector)
        },
        shutdown_rx.clone(),
    );
    let server_pipe = pipe_name.clone();
    let server_task = tokio::spawn(async move {
        serve_named_pipe(server_pipe, carousel, shutdown_rx, None)
            .await
            .unwrap();
    });

    // 1. 客户端可提前连接，但初始化结束前不应收到 Welcome。
    let mut client = connect_pipe_with_retry(&pipe_name).await;
    write_frame(
        &mut client,
        &ClientMsg::Hello {
            protocol_version: PROTOCOL_VERSION,
            viewport: ViewportSize {
                width: 160,
                height: 160,
            },
            debug: false,
        },
    )
    .await
    .unwrap();

    let mut byte = [0u8; 1];
    assert!(
        timeout(
            Duration::from_millis(100),
            tokio::io::AsyncReadExt::read(&mut client, &mut byte)
        )
        .await
        .is_err()
    );
    ready_tx.send(()).unwrap();

    let welcome: ServerEvent = timeout(Duration::from_secs(5), read_frame(&mut client))
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(
        welcome,
        ServerEvent::Welcome {
            protocol_version: PROTOCOL_VERSION,
            model_ready: false,
            image_count: 2,
        }
    );

    // 2. 收到初始背景帧，随后收到同代显著性检测补推帧。
    let first_frame: ServerEvent = timeout(Duration::from_secs(5), read_frame(&mut client))
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let (gen1, path1) = match first_frame {
        ServerEvent::BackgroundUpdated {
            generation,
            path,
            image_size,
            ..
        } => {
            assert_eq!(image_size, (320, 160));
            (generation, path)
        }
        other => panic!("预期 BackgroundUpdated，实际：{other:?}"),
    };

    let detected_frame: ServerEvent = timeout(Duration::from_secs(5), read_frame(&mut client))
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    match detected_frame {
        ServerEvent::BackgroundUpdated {
            generation,
            path,
            debug_overlay_png,
            ..
        } => {
            assert_eq!(generation, gen1);
            assert_eq!(path, path1);
            assert!(debug_overlay_png.is_none());
        }
        other => panic!("预期同代检测更新，实际：{other:?}"),
    }

    // 3. 开启调试线框，验证附带 PNG 字节。
    write_frame(&mut client, &ClientMsg::SetDebugOverlay { enabled: true })
        .await
        .unwrap();
    let mut got_overlay = false;
    for _ in 0..3 {
        let ev: ServerEvent = timeout(Duration::from_secs(5), read_frame(&mut client))
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        if let ServerEvent::BackgroundUpdated {
            generation,
            debug_overlay_png: Some(png),
            ..
        } = ev
        {
            assert_eq!(generation, gen1);
            assert!(png.starts_with(&[137, 80, 78, 71]));
            got_overlay = true;
            break;
        }
    }
    assert!(got_overlay, "开启调试后应收到调试线框 PNG");

    // 4. 手动切图，验证代次递增且切换到另一张图片。
    write_frame(&mut client, &ClientMsg::NextBackground)
        .await
        .unwrap();
    let next_ev: ServerEvent = timeout(Duration::from_secs(5), read_frame(&mut client))
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    match next_ev {
        ServerEvent::BackgroundUpdated {
            generation, path, ..
        } => {
            assert_eq!(generation, gen1 + 1);
            assert_ne!(path, path1);
        }
        other => panic!("预期切换后的背景事件，实际：{other:?}"),
    }

    // 5. 休眠与唤醒测试。
    write_frame(&mut client, &ClientMsg::SetSuspended { suspended: true })
        .await
        .unwrap();
    write_frame(&mut client, &ClientMsg::SetSuspended { suspended: false })
        .await
        .unwrap();

    // 6. 优雅停服。
    let _ = shutdown_tx.send(true);
    timeout(Duration::from_secs(5), server_task)
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn rejects_mismatched_protocol_version() {
    let temp = tempfile::tempdir().unwrap();
    let pipe_name = format!(r"\\.\pipe\smart-background-ver-{}", std::process::id());
    let config = AppConfig {
        images_dir: Some(temp.path().to_path_buf()),
        pipe_name: pipe_name.clone(),
        ..AppConfig::default()
    };

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let carousel = spawn_carousel(config, Arc::new(SaliencyDetector), shutdown_rx.clone());
    let server_pipe = pipe_name.clone();
    let server_task = tokio::spawn(async move {
        serve_named_pipe(server_pipe, carousel, shutdown_rx, None)
            .await
            .unwrap();
    });

    let mut client = connect_pipe_with_retry(&pipe_name).await;
    write_frame(
        &mut client,
        &ClientMsg::Hello {
            protocol_version: PROTOCOL_VERSION + 99,
            viewport: ViewportSize::DEFAULT,
            debug: false,
        },
    )
    .await
    .unwrap();

    let reply: ServerEvent = timeout(Duration::from_secs(5), read_frame(&mut client))
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(matches!(reply, ServerEvent::Error { .. }));

    let _ = shutdown_tx.send(true);
    timeout(Duration::from_secs(5), server_task)
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn prefetch_waits_for_rotation_and_sends_the_finished_crop_first() {
    let dir = tempfile::tempdir().unwrap();
    create_test_image(&dir.path().join("a.png"), 320, 160, true);
    create_test_image(&dir.path().join("b.png"), 320, 160, false);
    let config = AppConfig {
        images_dir: Some(dir.path().to_owned()),
        rotation_interval_secs: 1,
        ..AppConfig::default()
    };
    let (shutdown, rx) = watch::channel(false);
    let carousel = spawn_carousel(config, Arc::new(SaliencyDetector), rx);
    let (tx, mut events) = tokio::sync::mpsc::channel(16);
    let view = ViewportSize {
        width: 1,
        height: 1,
    };
    carousel.register_client(1, view, false, tx).await.unwrap();
    let mut frames = Vec::new();
    for _ in 0..2 {
        frames.push(
            timeout(Duration::from_secs(2), events.recv())
                .await
                .unwrap()
                .unwrap(),
        );
    }
    let ServerEvent::BackgroundUpdated {
        generation,
        path,
        crop,
        ..
    } = &frames[1]
    else {
        panic!()
    };
    assert_eq!(*generation, 1);
    assert_ne!(crop.x, 80);
    assert!(
        timeout(Duration::from_millis(200), events.recv())
            .await
            .is_err()
    );
    let next = timeout(Duration::from_secs(2), events.recv())
        .await
        .unwrap()
        .unwrap();
    let ServerEvent::BackgroundUpdated {
        generation: 2,
        path: next_path,
        crop: next_crop,
        debug_status,
        ..
    } = next
    else {
        panic!()
    };
    assert_ne!(&next_path, path);
    assert_ne!(next_crop.x, 80);
    assert!(debug_status.contains("显著性回退检测完成"));
    carousel.set_suspended(1, true).await;
    assert!(
        timeout(Duration::from_millis(1100), events.recv())
            .await
            .is_err()
    );
    shutdown.send(true).unwrap();
}
