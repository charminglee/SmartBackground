use super::*;

#[test]
fn persistent_entries_require_matching_image_and_model() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("a.png");
    std::fs::write(&path, [1]).unwrap();
    let key = ImageKey::read(&path).unwrap();
    let cache = AnalysisCache::open(dir.path(), "first".into());
    cache.persist(
        &key,
        &Analysis::Saliency(VisualRegion::empty((123, 321), "test")),
    );
    drop(cache);
    let cache = AnalysisCache::open(dir.path(), "first".into());
    assert!(matches!(cache.read(&key), Some(Analysis::Saliency(r)) if r.image_size == (123, 321)));
    assert!(
        AnalysisCache::open(dir.path(), "second".into())
            .read(&key)
            .is_none()
    );
    std::fs::write(&path, [1, 2]).unwrap();
    assert!(cache.read(&ImageKey::read(&path).unwrap()).is_none());
}
