use super::*;

fn sample_person(orientation: OrientationClass) -> DetectedPerson {
    let mut keypoints = [Keypoint::default(); 17];
    keypoints[KP_LEFT_SHOULDER] = Keypoint {
        x: 400.0,
        y: 300.0,
        confidence: 0.9,
        virtual_point: false,
    };
    keypoints[KP_RIGHT_SHOULDER] = Keypoint {
        x: 600.0,
        y: 300.0,
        confidence: 0.9,
        virtual_point: false,
    };
    keypoints[KP_LEFT_HIP] = Keypoint {
        x: 430.0,
        y: 1200.0,
        confidence: 0.9,
        virtual_point: false,
    };
    keypoints[KP_RIGHT_HIP] = Keypoint {
        x: 570.0,
        y: 1200.0,
        confidence: 0.9,
        virtual_point: false,
    };
    DetectedPerson {
        person_box: BackgroundRect {
            x: 300,
            y: 100,
            width: 400,
            height: 1600,
        },
        confidence: 0.95,
        keypoints,
        orientation,
        orientation_confidence: 0.92,
        regions: BodyRegions::default(),
    }
}

#[test]
fn prefers_chest_for_front_and_hip_for_back_when_both_cannot_fit() {
    let mut front = [sample_person(OrientationClass::Front)];
    let crop_front = analyze_persons_and_compute_crop(
        &mut front,
        (1000, 2000),
        ViewportSize {
            width: 1000,
            height: 600,
        },
    );
    let chest_y = front[0].regions.chest.unwrap().y;
    assert!(crop_front.y <= chest_y && crop_front.y + crop_front.height >= chest_y);

    let mut back = [sample_person(OrientationClass::Back)];
    let crop_back = analyze_persons_and_compute_crop(
        &mut back,
        (1000, 2000),
        ViewportSize {
            width: 1000,
            height: 600,
        },
    );
    let hip_y = back[0].regions.hip.unwrap().y;
    assert!(crop_back.y <= hip_y && crop_back.y + crop_back.height >= hip_y);
    assert!(crop_back.y > crop_front.y);
}
