//! SmartBackground 独立背景服务入口。

use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use tokio::sync::watch;
use tracing::{error, info};
use tracing_subscriber::EnvFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

use smart_background::carousel::spawn_carousel_with_loader;
use smart_background::config::{default_config_path, load_or_create_config, logs_dir};
use smart_background::ipc_server::serve_named_pipe;
use smart_background::vision::build_detector;

#[derive(Debug, Parser)]
#[command(
    name = "smart-background",
    about = "SmartBackground 独立 CLI 背景轮播与视觉裁剪服务（由其他进程按需调用）"
)]
struct Cli {
    /// 指定配置文件路径（缺省读取 ~/.smart-background/config.toml）。
    #[arg(long)]
    config: Option<PathBuf>,
    /// 临时覆盖背景图库目录。
    #[arg(long)]
    images_dir: Option<PathBuf>,
    /// 临时覆盖 ONNX 模型目录（缺省直接查找可执行文件旁边）。
    #[arg(long)]
    models_dir: Option<PathBuf>,
    /// 临时覆盖推理设备（auto／directml／directml-fp32／cpu，GPU 默认优先加载 FP16 副本）。
    #[arg(long)]
    device: Option<String>,
    /// 临时覆盖命名管道名称。
    #[arg(long)]
    pipe: Option<String>,
    /// 临时覆盖自动轮换间隔（秒）。
    #[arg(long)]
    rotation_interval: Option<u64>,
    /// 绑定调用方父进程 PID，父进程退出时自动优雅退出。
    #[arg(long)]
    parent_pid: Option<u32>,
    /// 当所有客户端断开且空闲超过指定秒数时自动优雅退出。
    #[arg(long)]
    idle_exit_secs: Option<u64>,
}

fn init_logging() -> Result<tracing_appender::non_blocking::WorkerGuard> {
    let dir = logs_dir();
    std::fs::create_dir_all(&dir)?;
    let file_appender = tracing_appender::rolling::never(&dir, "smart-background.log");
    let (non_blocking, guard) = tracing_appender::non_blocking(file_appender);

    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("smart_background=info"));

    tracing_subscriber::registry()
        .with(filter)
        .with(tracing_subscriber::fmt::layer().with_target(false))
        .with(
            tracing_subscriber::fmt::layer()
                .with_ansi(false)
                .with_target(false)
                .with_writer(non_blocking),
        )
        .init();
    Ok(guard)
}

#[tokio::main]
async fn main() -> Result<()> {
    let _log_guard = init_logging()?;
    let cli = Cli::parse();

    let config_path = cli.config.unwrap_or_else(default_config_path);
    let mut config = load_or_create_config(&config_path)?;
    if let Some(dir) = cli.images_dir {
        config.images_dir = Some(dir);
    }
    if let Some(dir) = cli.models_dir {
        config.models_dir = Some(dir);
    }
    if let Some(device) = cli.device {
        config.device = device;
    }
    if let Some(pipe) = cli.pipe {
        config.pipe_name = pipe;
    }
    if let Some(secs) = cli.rotation_interval {
        config.rotation_interval_secs = secs;
    }

    info!("========== SmartBackground 服务启动 ==========");
    info!("配置文件：{}", config_path.display());
    info!("命名管道：{}", config.pipe_name);
    info!("模型目录：{}", config.effective_models_dir().display());

    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let pipe_name = config.pipe_name.clone();
    let carousel = spawn_carousel_with_loader(config, build_detector, shutdown_rx.clone());

    if let Some(parent_pid) = cli.parent_pid {
        let parent_tx = shutdown_tx.clone();
        info!("已绑定调用方父进程监控：PID {parent_pid}");
        tokio::task::spawn_blocking(move || {
            wait_for_parent_exit(parent_pid);
            info!("检测到调用方父进程（PID {parent_pid}）已退出，正在停止服务……");
            let _ = parent_tx.send(true);
        });
    }

    let ctrl_c_tx = shutdown_tx.clone();
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            info!("收到退出信号，正在停止 SmartBackground 服务……");
            let _ = ctrl_c_tx.send(true);
        }
    });

    if let Err(error) = serve_named_pipe(pipe_name, carousel, shutdown_rx, cli.idle_exit_secs).await
    {
        error!("{error:#}");
        let _ = shutdown_tx.send(true);
        return Err(error);
    }

    let _ = shutdown_tx.send(true);
    info!("SmartBackground 服务已正常退出");
    Ok(())
}

/// 阻塞等待指定 Windows 父进程句柄结束，若父进程已提前退出则立即返回。
fn wait_for_parent_exit(pid: u32) {
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::System::Threading::{
        INFINITE, OpenProcess, PROCESS_SYNCHRONIZE, WaitForSingleObject,
    };

    if let Ok(handle) = unsafe { OpenProcess(PROCESS_SYNCHRONIZE, false, pid) } {
        unsafe {
            let _ = WaitForSingleObject(handle, INFINITE);
            let _ = CloseHandle(handle);
        }
    }
}
