use dashmap::DashMap;
use llm_suite_codec::error::{LlmError, LlmResult};
use llm_suite_types::llm::generation::wire_supported_thinking_levels;
use llm_suite_types::llm::LlmProfile;
use std::sync::{Arc, Mutex};

/// Manages LLM profiles with default-profile semantics (first registered
/// profile becomes the default; an explicit default can be set; removing the
/// default falls back to the first remaining profile).
#[derive(Clone)]
pub struct ProfileManager {
    profiles: Arc<DashMap<String, LlmProfile>>,
    default_id: Arc<Mutex<Option<String>>>,
}

impl ProfileManager {
    pub fn new() -> Self {
        Self {
            profiles: Arc::new(DashMap::new()),
            default_id: Arc::new(Mutex::new(None)),
        }
    }

    /// Register a profile, validating required fields (id/name/model) early
    /// so misconfiguration surfaces at assembly time. The first registered
    /// profile becomes the default.
    pub fn register(&self, profile: LlmProfile) -> LlmResult<()> {
        validate_profile(&profile)?;
        let is_first = self.profiles.is_empty();
        self.profiles.insert(profile.id.clone(), profile);
        if is_first {
            *llm_suite_common::lock::lock_ok(self.default_id.lock()) = Some(
                self.profiles
                    .iter()
                    .next()
                    .map(|r| r.key().clone())
                    .unwrap_or_default(),
            );
        }
        Ok(())
    }

    /// Resolve a profile by id; an empty id resolves to the default profile.
    pub fn get(&self, id: &str) -> Option<LlmProfile> {
        if id.is_empty() {
            return self.get_default();
        }
        self.profiles.get(id).map(|r| r.clone())
    }

    /// Get the default profile.
    pub fn get_default(&self) -> Option<LlmProfile> {
        let id = llm_suite_common::lock::lock_ok(self.default_id.lock()).clone()?;
        self.profiles.get(&id).map(|r| r.clone())
    }

    /// Set the default profile.
    pub fn set_default(&self, id: &str) -> LlmResult<()> {
        if !self.profiles.contains_key(id) {
            return Err(LlmError::ProfileNotFound(id.to_string()));
        }
        *llm_suite_common::lock::lock_ok(self.default_id.lock()) = Some(id.to_string());
        Ok(())
    }

    pub fn list(&self) -> Vec<LlmProfile> {
        self.profiles.iter().map(|r| r.clone()).collect()
    }

    /// Remove a profile; if it was the default, fall back to the first
    /// remaining profile (or none).
    pub fn remove(&self, id: &str) -> Option<LlmProfile> {
        let removed = self.profiles.remove(id).map(|(_, v)| v)?;
        let mut default_id = llm_suite_common::lock::lock_ok(self.default_id.lock());
        if default_id.as_deref() == Some(id) {
            *default_id = self.profiles.iter().next().map(|r| r.key().clone());
        }
        Some(removed)
    }

    pub fn clear(&self) {
        self.profiles.clear();
        *llm_suite_common::lock::lock_ok(self.default_id.lock()) = None;
    }

    pub fn has(&self, id: &str) -> bool {
        self.profiles.contains_key(id)
    }

    pub fn size(&self) -> usize {
        self.profiles.len()
    }

    pub fn default_id(&self) -> Option<String> {
        llm_suite_common::lock::lock_ok(self.default_id.lock()).clone()
    }
}

/// Validate a profile's required fields and format-specific generation
/// constraints (`api_key` is optional because it may be injected per
/// request).
pub fn validate_profile(profile: &LlmProfile) -> LlmResult<()> {
    if profile.id.trim().is_empty() {
        return Err(LlmError::ConfigError(
            "Profile validation failed: 'id' is required".to_string(),
        ));
    }
    if profile.name.trim().is_empty() {
        return Err(LlmError::ConfigError(format!(
            "Profile validation failed: profile '{}' is missing 'name'",
            profile.id
        )));
    }
    if profile.model.trim().is_empty() {
        return Err(LlmError::ConfigError(format!(
            "Profile validation failed: profile '{}' is missing 'model'",
            profile.id
        )));
    }
    if let Some(ref gen) = profile.generation {
        validate_generation_params(gen, &profile.format, &profile.id)?;
    }
    if let Err(reason) = llm_suite_types::llm::parse_request_limits(&profile.parameters) {
        return Err(LlmError::ConfigError(format!(
            "Profile '{}' has invalid request limits: {reason}",
            profile.id
        )));
    }
    if let Some(proxy) = profile.proxy.as_deref() {
        llm_suite_proxy::reject_userinfo(proxy).map_err(|_| {
            LlmError::ConfigError(format!(
                "Profile '{}' proxy must be route-only; store credentials as a proxy credential instead",
                profile.id
            ))
        })?;
    }
    Ok(())
}

/// Validate format-specific generation parameter constraints at profile
/// registration time. Constraints that depend on per-request values (e.g.
/// `budget_tokens < max_tokens`) are deferred to runtime validation.
fn validate_generation_params(
    gen: &llm_suite_types::llm::generation::LlmGenerationParams,
    format: &llm_suite_types::llm::LlmFormat,
    profile_id: &str,
) -> LlmResult<()> {
    if let Some(ref thinking) = gen.thinking {
        if let Some(ref levels) = thinking.levels {
            // Deployer declaration of support: it replaces the catalog
            // constraint at enrichment, but it must be a honest subset of
            // what the codec can emit. A declared level outside the wire
            // set (no builtin member and no value_map spelling) is a
            // configuration error, never a silent drop at call time.
            if levels.is_empty() {
                return Err(LlmError::ConfigError(format!(
                    "Profile '{profile_id}': thinking levels declaration must not be empty; omit it to use catalog derivation"
                )));
            }
            for (index, level) in levels.iter().enumerate() {
                if levels[..index].contains(level) {
                    return Err(LlmError::ConfigError(format!(
                        "Profile '{profile_id}': thinking levels declaration contains duplicate '{level}'"
                    )));
                }
            }
            let wire = wire_supported_thinking_levels(format, Some(thinking));
            for level in levels {
                if !wire.contains(level) {
                    return Err(LlmError::ConfigError(format!(
                        "Profile '{profile_id}': declared thinking level '{level}' cannot be emitted for format {}; define a value_map spelling for it or remove the declaration",
                        format.as_str()
                    )));
                }
            }
        }
        if let Some(ref value_map) = thinking.value_map {
            for key in value_map.keys() {
                if !llm_suite_types::llm::generation::ThinkingLevel::is_canonical_name(key) {
                    return Err(LlmError::ConfigError(format!(
                        "Profile '{profile_id}': thinking value_map key '{key}' is not a canonical level name (none, minimal, low, medium, high, xhigh, max)"
                    )));
                }
            }
        }
        if let Some(ref sampling) = thinking.sampling_by_level {
            for (key, value) in sampling {
                if !llm_suite_types::llm::generation::ThinkingLevel::is_canonical_name(key) {
                    return Err(LlmError::ConfigError(format!(
                        "Profile '{profile_id}': thinking sampling key '{key}' is not a canonical level name (none, minimal, low, medium, high, xhigh, max)"
                    )));
                }
                if !value.is_object() {
                    return Err(LlmError::ConfigError(format!(
                        "Profile '{profile_id}': thinking sampling override for '{key}' must be an object"
                    )));
                }
            }
        }
        if matches!(format, llm_suite_types::llm::LlmFormat::GeminiNative)
            && thinking.level.is_some()
            && thinking.budget_tokens.is_some()
        {
            return Err(LlmError::ConfigError(format!(
                "Profile '{}': Gemini thinkingLevel and thinkingBudget are mutually exclusive; set only one",
                profile_id
            )));
        }
        if matches!(format, llm_suite_types::llm::LlmFormat::Anthropic) {
            if let Some(budget) = thinking.budget_tokens {
                if budget < 1024 {
                    return Err(LlmError::ConfigError(format!(
                        "Profile '{}': Anthropic thinking budget_tokens must be at least 1024, got {}",
                        profile_id, budget
                    )));
                }
            }
        }
    }
    Ok(())
}

impl Default for ProfileManager {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm_suite_types::llm::LlmFormat;

    fn valid_profile() -> LlmProfile {
        LlmProfile {
            ws: None,
            id: "p1".to_string(),
            name: "test".to_string(),
            format: LlmFormat::OpenaiChat,
            provider_id: None,
            model: "gpt-4o".to_string(),
            supported_thinking_levels: Vec::new(),
            api_key: None,
            base_url: None,
            parameters: None,
            generation: None,
            timeout: None,
            max_retries: None,
            retry_delay: None,
            headers: None,
            metadata: None,
            tool_call_protocol: None,
            auth_type: None,
            custom_headers: None,
            custom_body: None,
            custom_body_enabled: None,
            query_params: None,
            stream_options: None,
            prompt_caching: None,
            token_estimation: None,
            context_window_size: None,
            max_output_tokens: None,
            proxy: None,
            no_proxy: None,
            circuit_breaker: None,
            auth: None,
            compat: None,
            identity: None,
            transport: None,
            env: None,
        }
    }

    fn profile_with_id(id: &str) -> LlmProfile {
        let mut p = valid_profile();
        p.id = id.to_string();
        p
    }

    #[test]
    fn embedded_proxy_credentials_are_rejected() {
        let mut embedded = valid_profile();
        embedded.proxy = Some("http://user:secret@127.0.0.1:8080".to_string());
        assert!(validate_profile(&embedded).is_err());
        let mut route_only = valid_profile();
        route_only.proxy = Some("http://127.0.0.1:8080".to_string());
        assert!(validate_profile(&route_only).is_ok());
    }

    #[test]
    fn register_validates_required_fields() {
        let manager = ProfileManager::new();

        let mut no_id = valid_profile();
        no_id.id = String::new();
        assert!(manager.register(no_id).is_err());

        let mut no_model = valid_profile();
        no_model.model = "   ".to_string();
        assert!(manager.register(no_model).is_err());

        assert!(manager.register(valid_profile()).is_ok());
        assert!(manager.get("p1").is_some());
    }

    #[test]
    fn first_registered_becomes_default_and_empty_get_resolves_to_default() {
        let manager = ProfileManager::new();
        manager.register(profile_with_id("p1")).unwrap();
        manager.register(profile_with_id("p2")).unwrap();

        assert_eq!(manager.get_default().unwrap().id, "p1");
        assert_eq!(manager.get("").unwrap().id, "p1");
        assert_eq!(manager.default_id().as_deref(), Some("p1"));
    }

    #[test]
    fn set_default_and_remove_fallback() {
        let manager = ProfileManager::new();
        manager.register(profile_with_id("p1")).unwrap();
        manager.register(profile_with_id("p2")).unwrap();

        manager.set_default("p2").unwrap();
        assert_eq!(manager.get_default().unwrap().id, "p2");
        assert!(manager.set_default("nope").is_err());

        manager.remove("p2");
        assert_eq!(manager.get_default().unwrap().id, "p1");

        manager.remove("p1");
        assert!(manager.get_default().is_none());
        assert!(manager.get("").is_none());
    }

    #[test]
    fn clear_and_has_and_size() {
        let manager = ProfileManager::new();
        manager.register(profile_with_id("p1")).unwrap();
        assert!(manager.has("p1"));
        assert_eq!(manager.size(), 1);

        manager.clear();
        assert_eq!(manager.size(), 0);
        assert!(!manager.has("p1"));
        assert!(manager.get_default().is_none());
    }

    #[test]
    fn gemini_thinking_level_and_budget_mutually_exclusive() {
        use llm_suite_types::llm::generation::{
            LlmGenerationParams, LlmThinkingConfig, ThinkingLevel,
        };

        let mut profile = valid_profile();
        profile.format = LlmFormat::GeminiNative;
        profile.generation = Some(LlmGenerationParams {
            thinking: Some(LlmThinkingConfig {
                level: Some(ThinkingLevel::High),
                budget_tokens: Some(1024),
                ..Default::default()
            }),
            ..Default::default()
        });
        assert!(validate_profile(&profile).is_err());
    }

    #[test]
    fn gemini_thinking_level_only_accepted() {
        use llm_suite_types::llm::generation::{
            LlmGenerationParams, LlmThinkingConfig, ThinkingLevel,
        };

        let mut profile = valid_profile();
        profile.format = LlmFormat::GeminiNative;
        profile.generation = Some(LlmGenerationParams {
            thinking: Some(LlmThinkingConfig {
                level: Some(ThinkingLevel::High),
                budget_tokens: None,
                ..Default::default()
            }),
            ..Default::default()
        });
        assert!(validate_profile(&profile).is_ok());
    }

    #[test]
    fn anthropic_budget_tokens_below_minimum_rejected() {
        use llm_suite_types::llm::generation::{LlmGenerationParams, LlmThinkingConfig};

        let mut profile = valid_profile();
        profile.format = LlmFormat::Anthropic;
        profile.generation = Some(LlmGenerationParams {
            thinking: Some(LlmThinkingConfig {
                level: None,
                budget_tokens: Some(512),
                ..Default::default()
            }),
            ..Default::default()
        });
        assert!(validate_profile(&profile).is_err());
    }

    #[test]
    fn anthropic_budget_tokens_above_minimum_accepted() {
        use llm_suite_types::llm::generation::{LlmGenerationParams, LlmThinkingConfig};

        let mut profile = valid_profile();
        profile.format = LlmFormat::Anthropic;
        profile.generation = Some(LlmGenerationParams {
            thinking: Some(LlmThinkingConfig {
                level: None,
                budget_tokens: Some(2048),
                ..Default::default()
            }),
            ..Default::default()
        });
        assert!(validate_profile(&profile).is_ok());
    }

    #[test]
    fn declared_thinking_levels_must_be_honest_wire_subset() {
        use llm_suite_types::llm::generation::{
            LlmGenerationParams, LlmThinkingConfig, ThinkingLevel,
        };
        use std::collections::HashMap;

        let declared =
            |levels: Vec<ThinkingLevel>,
             mut value_map: Option<HashMap<String, Option<serde_json::Value>>>| {
                let mut profile = valid_profile();
                profile.generation = Some(LlmGenerationParams {
                    thinking: Some(LlmThinkingConfig {
                        levels: Some(levels),
                        value_map: value_map.take(),
                        ..Default::default()
                    }),
                    ..Default::default()
                });
                profile
            };

        // Empty declaration is a configuration error, not a silent no-op.
        assert!(validate_profile(&declared(vec![], None)).is_err());
        // Duplicates are rejected.
        assert!(validate_profile(&declared(
            vec![ThinkingLevel::High, ThinkingLevel::High],
            None
        ))
        .is_err());
        // Gemini has no xhigh wire member: declaring it without a
        // value_map spelling cannot be emitted and is rejected.
        let mut gemini = declared(vec![ThinkingLevel::Xhigh], None);
        gemini.format = LlmFormat::GeminiNative;
        assert!(validate_profile(&gemini).is_err());
        // A value_map spelling makes the same declaration honest.
        let mut spelled = HashMap::new();
        spelled.insert("xhigh".to_string(), Some(serde_json::json!("extra-high")));
        let mut gemini_spelled = declared(vec![ThinkingLevel::Xhigh], Some(spelled));
        gemini_spelled.format = LlmFormat::GeminiNative;
        assert!(validate_profile(&gemini_spelled).is_ok());
        // Declaring a level the value_map marks unsupported contradicts
        // itself and is rejected.
        let mut nulled = HashMap::new();
        nulled.insert("high".to_string(), None);
        assert!(validate_profile(&declared(vec![ThinkingLevel::High], Some(nulled))).is_err());
        // A plain honest subset validates.
        assert!(validate_profile(&declared(
            vec![ThinkingLevel::Low, ThinkingLevel::High],
            None
        ))
        .is_ok());
    }

    #[test]
    fn thinking_map_keys_must_be_canonical_level_names() {
        use llm_suite_types::llm::generation::{LlmGenerationParams, LlmThinkingConfig};
        use std::collections::HashMap;

        let mut profile = valid_profile();
        let mut value_map = HashMap::new();
        value_map.insert("high".to_string(), Some(serde_json::json!("x-high")));
        let mut sampling = HashMap::new();
        sampling.insert("high".to_string(), serde_json::json!({"top_p": 0.1}));
        profile.generation = Some(LlmGenerationParams {
            thinking: Some(LlmThinkingConfig {
                level: Some(llm_suite_types::llm::generation::ThinkingLevel::High),
                value_map: Some(value_map),
                sampling_by_level: Some(sampling),
                ..Default::default()
            }),
            ..Default::default()
        });
        assert!(validate_profile(&profile).is_ok());

        let mut bad = valid_profile();
        let mut bad_map = HashMap::new();
        bad_map.insert("off".to_string(), Some(serde_json::json!("low")));
        bad.generation = Some(LlmGenerationParams {
            thinking: Some(LlmThinkingConfig {
                value_map: Some(bad_map),
                ..Default::default()
            }),
            ..Default::default()
        });
        assert!(validate_profile(&bad).is_err());

        let mut bad_sampling = valid_profile();
        let mut bad_values = HashMap::new();
        bad_values.insert("high".to_string(), serde_json::json!("flat"));
        bad_sampling.generation = Some(LlmGenerationParams {
            thinking: Some(LlmThinkingConfig {
                sampling_by_level: Some(bad_values),
                ..Default::default()
            }),
            ..Default::default()
        });
        assert!(validate_profile(&bad_sampling).is_err());
    }

    #[test]
    fn mistyped_request_limits_fail_profile_validation() {
        let mut profile = valid_profile();
        profile.parameters = Some(serde_json::json!({
            "request_limits": {"max_images_per_message": "two"}
        }));
        assert!(validate_profile(&profile).is_err());
    }
}
