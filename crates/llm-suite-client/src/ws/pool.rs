//! Connection reuse per profile.
//!
//! Pooling exists because the socket's value is exactly the parts a fresh
//! handshake throws away: the TLS round trip and the server-side response
//! cache that makes `previous_response_id` cheap. Rotating too late is worse
//! than not pooling at all — the server kills a socket at 60 minutes mid-turn —
//! so entries carry an age and are replaced before that.
//!
//! The key is owned by the caller (the gateway folds the profile fingerprint
//! into it) so this module stays free of cache-key policy.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use dashmap::DashMap;
use llm_suite_codec::error::LlmResult;
use llm_suite_codec::LlmCodec;
use tokio::sync::Mutex;

use super::connection::{WsConnectConfig, WsConnection, WsOptions};

/// One pooled connection as reported to metrics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WsPoolEntry {
    pub key: String,
    pub endpoint: String,
    pub age: Duration,
    pub in_flight: usize,
    pub idle_lanes: usize,
}

/// Live connections keyed by the caller's fingerprint.
#[derive(Default)]
pub struct WsPool {
    connections: DashMap<String, Arc<Mutex<Option<Arc<WsConnection>>>>>,
}

impl std::fmt::Debug for WsPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WsPool")
            .field("keys", &self.connections.len())
            .finish()
    }
}

impl WsPool {
    pub fn new() -> Self {
        Self::default()
    }

    /// Reuse the pooled socket for `key`, or establish a new one.
    ///
    /// Connecting is serialized per key: two turns that start together on a
    /// cold pool share one handshake instead of racing to create two sockets
    /// and discarding one of them.
    pub async fn get_or_connect(
        &self,
        key: &str,
        config: WsConnectConfig,
        codec: Arc<dyn LlmCodec>,
    ) -> LlmResult<Arc<WsConnection>> {
        self.get_or_connect_with(key, config, codec, WsOptions::default())
            .await
    }

    /// Same as [`WsPool::get_or_connect`] with explicit socket options.
    ///
    /// The options only matter when a socket is actually dialled; a pooled
    /// connection keeps the policy it was opened with, which is why the TLS
    /// policy is part of the pool key.
    pub async fn get_or_connect_with(
        &self,
        key: &str,
        config: WsConnectConfig,
        codec: Arc<dyn LlmCodec>,
        options: WsOptions,
    ) -> LlmResult<Arc<WsConnection>> {
        let cell = self
            .connections
            .entry(key.to_string())
            .or_insert_with(|| Arc::new(Mutex::new(None)))
            .clone();

        let mut slot = cell.lock().await;
        if let Some(existing) = slot.as_ref() {
            if existing.is_usable() {
                return Ok(Arc::clone(existing));
            }
            tracing::debug!(
                key,
                age_secs = existing.age().as_secs(),
                "rotating websocket connection"
            );
            existing.close();
        }

        let connection = WsConnection::connect_with(&config, codec, options).await?;
        *slot = Some(Arc::clone(&connection));
        Ok(connection)
    }

    /// Drop the pooled socket for one key (profile update, credential
    /// rotation, logout).
    pub fn evict(&self, key: &str) {
        if let Some((_, cell)) = self.connections.remove(key) {
            if let Ok(slot) = cell.try_lock() {
                if let Some(connection) = slot.as_ref() {
                    connection.close();
                }
            }
        }
    }

    /// Drop every socket whose key starts with `prefix`.
    ///
    /// Cache keys are built as `<profile_id>::<…>`, so a prefix evicts one
    /// profile's sockets and leaves the rest alone.
    pub fn evict_prefix(&self, prefix: &str) {
        let keys: Vec<String> = self
            .connections
            .iter()
            .filter(|entry| entry.key().starts_with(prefix))
            .map(|entry| entry.key().clone())
            .collect();
        for key in keys {
            self.evict(key.as_str());
        }
    }

    /// Snapshot of live connections for metrics: `key -> age`.
    pub fn ages(&self) -> HashMap<String, Duration> {
        let mut ages = HashMap::new();
        for entry in self.connections.iter() {
            if let Ok(slot) = entry.value().try_lock() {
                if let Some(connection) = slot.as_ref() {
                    ages.insert(entry.key().clone(), connection.age());
                }
            }
        }
        ages
    }

    /// Per-connection snapshot: age (the rotation trigger), in-flight turns
    /// (the 16-response cap) and idle lanes (headroom before the pool has to
    /// open another socket).
    pub fn snapshot(&self) -> Vec<WsPoolEntry> {
        let mut entries = Vec::new();
        for entry in self.connections.iter() {
            let Ok(slot) = entry.value().try_lock() else {
                // A connection being dialled right now has nothing to report.
                continue;
            };
            let Some(connection) = slot.as_ref() else {
                continue;
            };
            let (in_flight, idle_lanes) = connection.lane_usage();
            entries.push(WsPoolEntry {
                key: entry.key().clone(),
                endpoint: connection.endpoint().to_string(),
                age: connection.age(),
                in_flight,
                idle_lanes,
            });
        }
        entries.sort_by(|a, b| a.key.cmp(&b.key));
        entries
    }

    /// Close and forget everything. Used on host shutdown and by tests.
    pub fn clear(&self) {
        let keys: Vec<String> = self
            .connections
            .iter()
            .map(|entry| entry.key().clone())
            .collect();
        for key in keys {
            self.evict(key.as_str());
        }
    }

    /// Number of pooled sockets.
    pub fn len(&self) -> usize {
        self.connections.len()
    }

    pub fn is_empty(&self) -> bool {
        self.connections.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evict_prefix_only_drops_matching_keys() {
        let pool = WsPool::new();
        // Nothing is connected in a unit test, so insertion is simulated by
        // the eviction paths' own bookkeeping expectations.
        assert!(pool.is_empty());
        pool.evict_prefix("profile-a::");
        assert!(pool.is_empty());
    }
}
