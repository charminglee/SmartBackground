//! 只缓存与视口无关的检测数据。磁盘不可写时仍可使用内存缓存。

use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use lru::LruCache;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use tracing::warn;

use super::{VisualRegion, pose::DetectedPerson};
use crate::gallery::ImageKey;

#[derive(Clone, Serialize, Deserialize)]
pub(super) enum Analysis {
    People {
        size: (u32, u32),
        persons: Vec<DetectedPerson>,
        classified: bool,
    },
    Saliency(VisualRegion),
}

pub(super) struct AnalysisCache {
    memory: LruCache<ImageKey, Arc<Mutex<Option<Analysis>>>>,
    db: Option<Connection>,
    model: String,
}

impl AnalysisCache {
    pub fn open(dir: &Path, model: String) -> Self {
        let db = (|| -> Result<Connection> {
            std::fs::create_dir_all(dir)?;
            let db = Connection::open(dir.join("inference.sqlite3"))?;
            db.busy_timeout(std::time::Duration::from_millis(50))?;
            db.execute_batch("PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;
                CREATE TABLE IF NOT EXISTS analysis (
                    path BLOB PRIMARY KEY, stamp TEXT NOT NULL, model TEXT NOT NULL, data BLOB NOT NULL
                );")?;
            Ok(db)
        })().map_err(|e| warn!("无法打开推理缓存：{e}")).ok();
        Self {
            memory: LruCache::new(NonZeroUsize::new(512).unwrap()),
            db,
            model,
        }
    }

    pub fn entry(&mut self, key: &ImageKey) -> Arc<Mutex<Option<Analysis>>> {
        if let Some(hit) = self.memory.get(key) {
            return Arc::clone(hit);
        }
        let entry = Arc::new(Mutex::new(self.read(key)));
        self.memory.put(key.clone(), Arc::clone(&entry));
        entry
    }

    fn read(&self, key: &ImageKey) -> Option<Analysis> {
        let db = self.db.as_ref()?;
        let bytes: Vec<u8> = db
            .query_row(
                "SELECT data FROM analysis WHERE path=?1 AND stamp=?2 AND model=?3",
                params![
                    key.path.as_os_str().as_encoded_bytes(),
                    key.stamp(),
                    self.model
                ],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| warn!("读取推理缓存失败：{e}"))
            .ok()??;
        serde_json::from_slice(&bytes).ok()
    }

    pub fn persist(&self, key: &ImageKey, value: &Analysis) {
        if let Some(db) = &self.db
            && let Ok(bytes) = serde_json::to_vec(value)
            && let Err(e) = db.execute(
                "INSERT OR REPLACE INTO analysis(path,stamp,model,data) VALUES(?1,?2,?3,?4)",
                params![
                    key.path.as_os_str().as_encoded_bytes(),
                    key.stamp(),
                    self.model,
                    bytes
                ],
            )
        {
            warn!("写入推理缓存失败：{e}");
        }
    }
}

#[cfg(test)]
mod tests {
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
        assert!(
            matches!(cache.read(&key), Some(Analysis::Saliency(r)) if r.image_size == (123, 321))
        );
        assert!(
            AnalysisCache::open(dir.path(), "second".into())
                .read(&key)
                .is_none()
        );
        std::fs::write(&path, [1, 2]).unwrap();
        assert!(cache.read(&ImageKey::read(&path).unwrap()).is_none());
    }
}
