//! SmartBackground 与客户端之间的 Windows 命名管道强类型通信协议。

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// 当前通信协议版本号，握手阶段强制校验。
pub const PROTOCOL_VERSION: u16 = 1;

/// 默认 Windows 命名管道地址。
pub const DEFAULT_PIPE_NAME: &str = r"\\.\pipe\smart-background";

/// 单帧最大载荷上限（32 MiB），防止异常帧导致内存溢出。
pub const MAX_FRAME_BYTES: usize = 32 * 1024 * 1024;

/// 图像坐标系中的矩形区域（以应用 EXIF 方向后的原图像素为单位）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct BackgroundRect {
    pub x: i32,
    pub y: i32,
    pub width: i32,
    pub height: i32,
}

impl BackgroundRect {
    pub fn is_empty(self) -> bool {
        self.width <= 0 || self.height <= 0
    }
}

/// 客户端视口尺寸（逻辑或物理像素比例，宽和高均需大于 0）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ViewportSize {
    pub width: u32,
    pub height: u32,
}

impl ViewportSize {
    pub const DEFAULT: Self = Self {
        width: 1315,
        height: 1000,
    };

    pub fn normalized(self) -> Self {
        if self.width == 0 || self.height == 0 {
            Self::DEFAULT
        } else {
            self
        }
    }
}

/// 客户端发送给 SmartBackground 服务端的消息。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClientMsg {
    /// 握手注册当前视口与调试开关，服务端应答后立即推送当前背景帧。
    Hello {
        protocol_version: u16,
        viewport: ViewportSize,
        debug: bool,
    },
    /// 窗口尺寸变化防抖后更新视口比例，服务端按新视口重算焦点裁剪框。
    UpdateViewport(ViewportSize),
    /// 手动切换到下一张背景图（对应 `↓` 快捷键）。
    NextBackground,
    /// 切换当前客户端的 AI 调试线框附带状态（对应 `F12` 快捷键）。
    SetDebugOverlay { enabled: bool },
    /// 通知服务端当前客户端是否休眠（如窗口最小化）；全客户端休眠后服务端自动停推省电。
    SetSuspended { suspended: bool },
    /// 请求服务端重新扫描图库目录。
    ReloadGallery,
}

/// SmartBackground 服务端推送给客户端的事件。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ServerEvent {
    /// 握手成功应答。
    Welcome {
        protocol_version: u16,
        model_ready: bool,
        image_count: usize,
    },
    /// 背景帧状态更新；同代仅更新裁剪框或调试线框时保持 `generation` 不变。
    BackgroundUpdated {
        generation: u64,
        /// 原图本地绝对路径（策略 A：客户端自行无损读盘解码并按裁剪框居中铺满）。
        path: PathBuf,
        /// 应用 EXIF 方向后的原图宽高。
        image_size: (u32, u32),
        /// 推荐视口裁剪矩形。
        crop: BackgroundRect,
        /// AI 调试线框 PNG 字节，仅在开启调试模式且生成成功时携带。
        debug_overlay_png: Option<Vec<u8>>,
        /// 识别或调试状态说明文本。
        debug_status: String,
    },
    /// 图库为空时通知客户端清空背景并回退纯底色。
    Cleared,
    /// 协议不匹配或请求错误提示。
    Error { message: String },
}

/// 协议帧编解码与传输错误。
#[derive(Debug, Error)]
pub enum ProtocolError {
    #[error("序列化或反序列化协议帧失败：{0}")]
    Codec(#[from] postcard::Error),
    #[error("协议帧大小超限：{size} 字节（上限 {max} 字节）")]
    FrameTooLarge { size: usize, max: usize },
    #[error("底层管道读写失败：{0}")]
    Io(#[from] std::io::Error),
}

/// 将任意协议消息编码为「4 字节小端长度前缀 ＋ postcard 载荷」。
pub fn encode_frame<T: Serialize>(message: &T) -> Result<Vec<u8>, ProtocolError> {
    let payload = postcard::to_stdvec(message)?;
    if payload.len() > MAX_FRAME_BYTES {
        return Err(ProtocolError::FrameTooLarge {
            size: payload.len(),
            max: MAX_FRAME_BYTES,
        });
    }
    let mut frame = Vec::with_capacity(4 + payload.len());
    frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// 从完整载荷字节反序列化协议消息。
pub fn decode_payload<T: for<'de> Deserialize<'de>>(payload: &[u8]) -> Result<T, ProtocolError> {
    if payload.len() > MAX_FRAME_BYTES {
        return Err(ProtocolError::FrameTooLarge {
            size: payload.len(),
            max: MAX_FRAME_BYTES,
        });
    }
    Ok(postcard::from_bytes(payload)?)
}

#[cfg(feature = "tokio-io")]
pub mod async_io {
    use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};

    use super::{MAX_FRAME_BYTES, ProtocolError, decode_payload, encode_frame};
    use serde::{Deserialize, Serialize};

    /// 向异步流写入一个完整协议帧并刷新。
    pub async fn write_frame<W, T>(writer: &mut W, message: &T) -> Result<(), ProtocolError>
    where
        W: AsyncWrite + Unpin,
        T: Serialize,
    {
        let frame = encode_frame(message)?;
        writer.write_all(&frame).await?;
        writer.flush().await?;
        Ok(())
    }

    /// 从异步流读取一个完整协议帧；对端优雅关闭时返回 `Ok(None)`。
    pub async fn read_frame<R, T>(reader: &mut R) -> Result<Option<T>, ProtocolError>
    where
        R: AsyncRead + Unpin,
        T: for<'de> Deserialize<'de>,
    {
        let mut header = [0u8; 4];
        match reader.read_exact(&mut header).await {
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
            Err(error) => return Err(ProtocolError::Io(error)),
        }
        let length = u32::from_le_bytes(header) as usize;
        if length > MAX_FRAME_BYTES {
            return Err(ProtocolError::FrameTooLarge {
                size: length,
                max: MAX_FRAME_BYTES,
            });
        }
        let mut payload = vec![0u8; length];
        reader.read_exact(&mut payload).await?;
        Ok(Some(decode_payload(&payload)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_client_and_server_messages() {
        let hello = ClientMsg::Hello {
            protocol_version: PROTOCOL_VERSION,
            viewport: ViewportSize {
                width: 1920,
                height: 1080,
            },
            debug: true,
        };
        let encoded = encode_frame(&hello).expect("编码 Hello 失败");
        let length = u32::from_le_bytes(encoded[..4].try_into().unwrap()) as usize;
        assert_eq!(length, encoded.len() - 4);
        let decoded: ClientMsg = decode_payload(&encoded[4..]).expect("解码 Hello 失败");
        assert_eq!(decoded, hello);

        let event = ServerEvent::BackgroundUpdated {
            generation: 7,
            path: PathBuf::from(r"E:\Images\1\demo.png"),
            image_size: (2560, 1440),
            crop: BackgroundRect {
                x: 120,
                y: 0,
                width: 1920,
                height: 1440,
            },
            debug_overlay_png: Some(vec![137, 80, 78, 71]),
            debug_status: "显著性回退检测".to_string(),
        };
        let encoded = encode_frame(&event).expect("编码事件失败");
        let decoded: ServerEvent = decode_payload(&encoded[4..]).expect("解码事件失败");
        assert_eq!(decoded, event);
    }
}
