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
