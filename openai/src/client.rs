use crate::PROVIDER_NAME;
use crate::{
    DEEPSEEK_BASE_URL, DEFAULT_AUDIO_FORMAT, DEFAULT_AUDIO_MODEL, DEFAULT_AUDIO_VOICE,
    DEFAULT_BASE_URL, DEFAULT_EMBEDDING_DIM, DEFAULT_EMBEDDING_MODEL, DEFAULT_IDLE_TIMEOUT,
    DEFAULT_IMAGE_MODEL, DEFAULT_MODEL, DEFAULT_MODERATION_MODEL, DEFAULT_TRANSCRIPTION_MODEL,
    OPENROUTER_BASE_URL,
    error::OpenAIError,
    request::{
        ChatCompletionRequest, ChatMessagePayload, ParameterSnapshot, ResponsesInputItem,
        ResponsesRequest, ResponsesTool, ToolPayload, convert_responses_tools, convert_tools,
        responses_tool_choice, to_chat_messages, to_responses_input,
    },
    response::{
        ChatCompletionChunk, ChatCompletionUsage, DeltaToolCall, ResponsesOutputItem,
        ResponsesReasoningSummary, ResponsesStreamEvent, ResponsesUsage, should_skip_event,
    },
};
use aither_core::time::sleep;
use aither_core::{
    LanguageModel,
    llm::{
        Classify, Event, GenerateError, LLMRequest, ReasoningState, RetryPolicy, TokenCounting,
        ToolCall, Usage,
        model::{Ability, Profile as ModelProfile, ToolChoice},
        oneshot,
    },
};
use futures_core::Stream;
use futures_lite::StreamExt;
use std::{
    collections::HashMap,
    future::Future,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};
use zenwave::{Client, client, header};

/// Runs `fut`, failing with [`OpenAIError::IdleTimeout`] when it has not
/// completed within `idle`.
///
/// Bytes that never come are the signature of a socket that died while the
/// machine slept, so every wait on the server — for the response to start and
/// for each stream event — goes through this.
async fn within_idle<T>(idle: Duration, fut: impl Future<Output = T>) -> Result<T, OpenAIError> {
    futures_lite::future::or(async move { Ok(fut.await) }, async move {
        sleep(idle).await;
        Err(OpenAIError::IdleTimeout { idle })
    })
    .await
}

/// [`within_idle`] for a request future that fails with a zenwave error.
async fn request_within_idle<T>(
    idle: Duration,
    fut: impl Future<Output = Result<T, zenwave::Error>>,
) -> Result<T, OpenAIError> {
    within_idle(idle, fut).await?.map_err(OpenAIError::Http)
}

/// Result of attempting to establish an SSE stream.
type SseStreamResult = Result<zenwave::sse::SseStream, OpenAIError>;

/// Attempt to make an SSE request with retry logic.
///
/// Returns a streaming SSE connection on success, or the last error on failure.
async fn sse_request_with_retry<F, Fut>(cfg: &Config, make_request: F) -> SseStreamResult
where
    F: Fn() -> Fut,
    Fut: std::future::Future<Output = SseStreamResult>,
{
    let policy = &cfg.retry;
    let mut attempt = 0;

    loop {
        match make_request().await {
            Ok(stream) => return Ok(stream),
            Err(err) => {
                let failure = err.failure();
                if policy.allows(attempt, &failure) {
                    let delay = policy.delay(attempt, &failure);
                    tracing::warn!(
                        attempt = attempt + 1,
                        max_retries = policy.max_retries,
                        delay_ms = delay.as_millis(),
                        error = %err,
                        "Request failed, retrying"
                    );
                    sleep(delay).await;
                    attempt += 1;
                } else {
                    return Err(err);
                }
            }
        }
    }
}

/// `OpenAI` model backed by the Responses API by default, with legacy
/// `chat.completions` support for compatibility.
#[derive(Clone, Debug)]
pub struct OpenAI {
    inner: Arc<Config>,
}

/// Selects which `OpenAI` API surface to use.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ApiKind {
    /// The recommended Responses API.
    Responses,
    /// Legacy Chat Completions API (deprecated by `OpenAI`).
    ChatCompletions,
}

impl OpenAI {
    /// Create a new client using the provided API key and default model.
    pub fn new(api_key: impl Into<String>) -> Self {
        Self::builder(api_key).build()
    }

    /// Create a client configured for [`Deepseek`](https://api-docs.deepseek.com)'s OpenAI-compatible endpoint.
    pub fn deepseek(api_key: impl Into<String>) -> Self {
        Self::builder(api_key).base_url(DEEPSEEK_BASE_URL).build()
    }

    /// Create a client configured for [`OpenRouter`](https://openrouter.ai)'s OpenAI-compatible endpoint.
    pub fn openrouter(api_key: impl Into<String>) -> Self {
        Self::builder(api_key).base_url(OPENROUTER_BASE_URL).build()
    }

    /// Start building an [`OpenAI`] client with custom configuration.
    #[must_use]
    pub fn builder(api_key: impl Into<String>) -> Builder {
        Builder::new(api_key)
    }

    /// Override the default chat model in-place.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        let model = sanitize_model(model);
        let cfg = Arc::make_mut(&mut self.inner);
        #[cfg(feature = "tokenizer")]
        {
            cfg.vocabulary = aither_core::tokenizer::Vocabulary::for_model(&model);
        }
        cfg.chat_model = model;
        cfg.cached_context_length = Arc::new(OnceLock::new());
        self
    }

    /// Override the REST base URL (useful for OpenAI-compatible endpoints).
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        let cfg = Arc::make_mut(&mut self.inner);
        cfg.base_url = base_url.into();
        cfg.prompt_excludes_cached = Arc::new(AtomicBool::new(false));
        cfg.cached_context_length = Arc::new(OnceLock::new());
        self
    }

    /// Override the idle timeout in-place; see [`Builder::idle_timeout`].
    #[must_use]
    pub fn with_idle_timeout(mut self, idle_timeout: Duration) -> Self {
        Arc::make_mut(&mut self.inner).idle_timeout = idle_timeout;
        self
    }

    /// Select which `OpenAI` API to call.
    #[must_use]
    pub fn with_api(mut self, api: ApiKind) -> Self {
        let cfg = Arc::make_mut(&mut self.inner);
        cfg.api_kind = api;
        cfg.prompt_excludes_cached = Arc::new(AtomicBool::new(false));
        self
    }

    /// Use the recommended Responses API.
    #[must_use]
    pub fn with_responses_api(self) -> Self {
        self.with_api(ApiKind::Responses)
    }

    /// Use the legacy Chat Completions API (deprecated by `OpenAI`).
    #[must_use]
    pub fn with_chat_completions_api(self) -> Self {
        self.with_api(ApiKind::ChatCompletions)
    }

    /// Send deprecated `max_tokens` alongside `max_completion_tokens` for compatibility.
    ///
    /// `OpenAI` deprecates `max_tokens` and it is incompatible with reasoning models.
    #[must_use]
    pub fn with_legacy_max_tokens(mut self, enabled: bool) -> Self {
        Arc::make_mut(&mut self.inner).legacy_max_tokens = enabled;
        self
    }

    /// Override the embeddings model identifier.
    #[must_use]
    pub fn with_embedding_model(mut self, model: impl Into<String>) -> Self {
        let model = sanitize_model(model);
        let cfg = Arc::make_mut(&mut self.inner);
        cfg.embedding_model = model;
        if let Some(dim) = infer_embedding_dim(&cfg.embedding_model) {
            cfg.embedding_dimensions = dim;
        }
        self
    }

    /// Override the embedding dimension (defaults depend on model).
    #[must_use]
    pub fn with_embedding_dimensions(mut self, dimensions: usize) -> Self {
        Arc::make_mut(&mut self.inner).embedding_dimensions = dimensions;
        self
    }

    /// Override the image generation model identifier.
    #[must_use]
    pub fn with_image_model(mut self, model: impl Into<String>) -> Self {
        Arc::make_mut(&mut self.inner).image_model = sanitize_model(model);
        self
    }

    /// Override the default text-to-speech model identifier.
    #[must_use]
    pub fn with_audio_model(mut self, model: impl Into<String>) -> Self {
        Arc::make_mut(&mut self.inner).audio_model = sanitize_model(model);
        self
    }

    /// Set the default text-to-speech voice (e.g., `alloy`).
    #[must_use]
    pub fn with_audio_voice(mut self, voice: impl Into<String>) -> Self {
        Arc::make_mut(&mut self.inner).audio_voice = voice.into();
        self
    }

    /// Set the preferred audio format (`mp3`, `wav`, `flac`).
    #[must_use]
    pub fn with_audio_format(mut self, format: impl Into<String>) -> Self {
        Arc::make_mut(&mut self.inner).audio_format = format.into();
        self
    }

    /// Override the transcription model identifier.
    #[must_use]
    pub fn with_transcription_model(mut self, model: impl Into<String>) -> Self {
        Arc::make_mut(&mut self.inner).transcription_model = sanitize_model(model);
        self
    }

    /// Override the moderation model identifier.
    #[must_use]
    pub fn with_moderation_model(mut self, model: impl Into<String>) -> Self {
        Arc::make_mut(&mut self.inner).moderation_model = sanitize_model(model);
        self
    }

    pub(crate) fn config(&self) -> Arc<Config> {
        self.inner.clone()
    }
}

impl LanguageModel for OpenAI {
    type Error = OpenAIError;

    fn token_counting(&self) -> TokenCounting {
        #[cfg(feature = "tokenizer")]
        if self.inner.vocabulary.is_some() {
            return TokenCounting::Local;
        }
        TokenCounting::None
    }

    #[allow(clippy::unused_async_trait_impl)]
    async fn count_tokens(
        &self,
        request: &LLMRequest,
    ) -> Result<Option<u32>, GenerateError<Self::Error>> {
        #[cfg(feature = "tokenizer")]
        if let Some(vocabulary) = self.inner.vocabulary {
            let request = request.clone();
            return Ok(Some(
                blocking::unblock(move || vocabulary.count_request(&request)).await,
            ));
        }
        let _ = request;
        Ok(None)
    }

    fn count_text(&self, text: &str) -> Option<u32> {
        #[cfg(feature = "tokenizer")]
        if let Some(vocabulary) = self.inner.vocabulary {
            return Some(vocabulary.count_text(text));
        }
        let _ = text;
        None
    }

    #[allow(clippy::too_many_lines)]
    fn respond(
        &self,
        request: LLMRequest,
    ) -> impl Stream<Item = Result<Event, Self::Error>> + Send {
        let cfg = self.inner.clone();
        let (messages, parameters, tool_defs) = request.into_parts();
        let tool_defs = filter_tool_definitions(tool_defs, &parameters.tool_choice);
        let mut snapshot = ParameterSnapshot::from(&parameters);
        snapshot.legacy_max_tokens = cfg.legacy_max_tokens;
        let has_attachments = messages.iter().any(|msg| !msg.attachments().is_empty());
        let has_audio = messages.iter().any(|message| {
            message
                .attachments()
                .iter()
                .any(|attachment| attachment.media_type().as_ref().starts_with("audio/"))
        });
        let effective_api_kind = if cfg.api_kind == ApiKind::Responses && has_audio {
            ApiKind::ChatCompletions
        } else {
            cfg.api_kind
        };

        async_stream::stream! {
            if effective_api_kind == ApiKind::ChatCompletions
                && messages.iter().flat_map(aither_core::llm::Message::attachments).any(|attachment| {
                    let media_type = attachment.media_type().as_ref();
                    !media_type.starts_with("image/") && !media_type.starts_with("audio/")
                })
            {
                yield Err(OpenAIError::Api(
                    "Chat Completions accepts only image and audio attachments".to_string(),
                ));
                return;
            }

            if effective_api_kind == ApiKind::Responses
                && messages.iter().flat_map(aither_core::llm::Message::attachments).any(|attachment| {
                    attachment.media_type().as_ref().starts_with("video/")
                })
            {
                yield Err(OpenAIError::Api(
                    "OpenAI Responses API does not support video attachments".to_string(),
                ));
                return;
            }

            if effective_api_kind == ApiKind::ChatCompletions
                && (!snapshot.openai_tools.is_empty() || snapshot.websearch || snapshot.code_execution)
            {
                yield Err(OpenAIError::Api(
                    "OpenAI native hosted tools require the Responses API".to_string(),
                ));
                return;
            }

            let messages = if has_attachments && effective_api_kind == ApiKind::Responses {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    match crate::attachments::resolve_messages(&cfg, messages).await {
                        Ok(resolved) => resolved,
                        Err(err) => {
                            yield Err(err);
                            return;
                        }
                    }
                }
                #[cfg(target_arch = "wasm32")]
                {
                    yield Err(OpenAIError::Api(
                        "file:// attachments are not supported on wasm32 targets".to_string(),
                    ));
                    return;
                }
            } else {
                messages
            };

            match effective_api_kind {
                ApiKind::ChatCompletions => {
                    let payload_messages = match to_chat_messages(&messages).await {
                        Ok(payload) => payload,
                        Err(error) => {
                            yield Err(error);
                            return;
                        }
                    };
                    let openai_tools = if tool_defs.is_empty() {
                        None
                    } else {
                        Some(convert_tools(tool_defs))
                    };

                    let mut events = chat_completions_stream(
                        cfg,
                        payload_messages,
                        snapshot,
                        openai_tools,
                    );

                    while let Some(event) = events.next().await {
                        yield event;
                    }
                }
                ApiKind::Responses => {
                    let responses_input = match to_responses_input(&messages) {
                        Ok(input) => input,
                        Err(err) => {
                            yield Err(err);
                            return;
                        }
                    };

                    let mut events = responses_stream(
                        cfg,
                        responses_input,
                        snapshot,
                        tool_defs,
                    );

                    while let Some(event) = events.next().await {
                        yield event;
                    }
                }
            }
        }
    }

    fn complete(&self, prefix: &str) -> impl Stream<Item = Result<Event, Self::Error>> + Send {
        self.respond(oneshot(
            "Continue the user provided text without additional commentary.",
            prefix,
        ))
    }

    fn retry_policy(&self) -> RetryPolicy {
        self.inner.retry
    }

    fn profile(&self) -> impl Future<Output = Result<ModelProfile, Self::Error>> + Send {
        let cfg = self.inner.clone();
        async move {
            let context_length = if let Some(&cached) = cfg.cached_context_length.get() {
                cached
            } else if let Some(known) = aither_models::lookup(&cfg.chat_model)
                .and_then(aither_models::ModelEntry::max_input_tokens)
            {
                let _ = cfg.cached_context_length.set(known);
                known
            } else {
                let fetched = fetch_model_context_length(&cfg).await.map_err(|e| {
                    OpenAIError::Api(format!(
                        "cannot determine context length for model '{model}': \
                         {models_url} request failed ({e}) and aither-models has no entry",
                        model = cfg.chat_model,
                        models_url = cfg.request_url("/models"),
                    ))
                })?;
                let _ = cfg.cached_context_length.set(fetched);
                fetched
            };

            let mut profile = ModelProfile::new(
                cfg.chat_model.clone(),
                "OpenAI",
                cfg.chat_model.clone(),
                "OpenAI GPT family model",
                context_length,
            )
            .with_ability(Ability::ToolUse);
            if takes_per_message_effort(&cfg) {
                profile.abilities.push(Ability::PerMessageEffort);
            }
            profile.default_reasoning_effort =
                aither_models::default_reasoning_effort(&cfg.chat_model);
            for ability in &cfg.native_abilities {
                if !profile.abilities.contains(ability) {
                    profile.abilities.push(*ability);
                }
            }
            Ok(profile)
        }
    }
}

/// Whether this client's model takes a `configuration_update` input item:
/// the registry lists the model for it, and the client sends it through
/// `OpenAI`'s own Responses API. Chat Completions has no such item, and an
/// `OpenAI`-compatible endpoint behind another base URL does not document one.
///
/// aither sends neither `truncation: "auto"` nor server-side compaction, which
/// `OpenAI` does not combine with configuration updates.
fn takes_per_message_effort(cfg: &Config) -> bool {
    cfg.api_kind == ApiKind::Responses
        && cfg.base_url.trim_end_matches('/') == DEFAULT_BASE_URL
        && aither_models::lookup(&cfg.chat_model)
            .is_some_and(|entry| entry.has_ability(Ability::PerMessageEffort))
}

/// Fetch context window size from the models API.
async fn fetch_model_context_length(cfg: &Config) -> Result<u32, OpenAIError> {
    use crate::response::ModelsListResponse;

    let url = cfg.request_url("/models");
    let mut backend = client();
    let mut builder = backend
        .get(&url)
        .map_err(OpenAIError::Http)?
        .header(
            header::AUTHORIZATION.as_str(),
            format!("Bearer {}", cfg.api_key),
        )
        .map_err(OpenAIError::Http)?;
    for (name, value) in &cfg.extra_headers {
        builder = builder
            .header(name.clone(), value.clone())
            .map_err(OpenAIError::Http)?;
    }
    let response: ModelsListResponse =
        request_within_idle(cfg.idle_timeout, builder.json()).await?;

    // Find matching model
    let mut model_found = false;
    for model in response.data {
        if model.id == cfg.chat_model {
            model_found = true;
            if let Some(ctx) = model.context_length.or(model.max_tokens) {
                tracing::debug!(
                    "Fetched context_length={} for model '{}'",
                    ctx,
                    cfg.chat_model
                );
                return Ok(ctx);
            }
        }
    }

    // More specific error message
    if model_found {
        Err(OpenAIError::Api(format!(
            "Model '{}' found but missing context_length field (proxy may not support it)",
            cfg.chat_model
        )))
    } else {
        Err(OpenAIError::Api(format!(
            "Model '{}' not found in /models response",
            cfg.chat_model
        )))
    }
}

fn chat_completions_stream(
    cfg: Arc<Config>,
    payload_messages: Vec<ChatMessagePayload>,
    snapshot: ParameterSnapshot,
    openai_tools: Option<Vec<ToolPayload>>,
) -> impl Stream<Item = Result<Event, OpenAIError>> + Send + Unpin {
    Box::pin(chat_completions_stream_inner(
        cfg,
        payload_messages,
        snapshot,
        openai_tools,
    ))
}

/// Accumulated tool call state for streaming.
#[derive(Debug, Default)]
struct ToolCallAccumulator {
    id: Option<String>,
    name: Option<String>,
    arguments: String,
    /// Bytes of `arguments` already emitted as `ToolCallDelta` fragments.
    emitted: usize,
    /// Whether the first `ToolCallDelta` announcing id and name went out.
    announced: bool,
}

/// Merge one `delta.tool_calls` entry into the accumulator for its index.
///
/// Compatible servers are expected to omit `id`/`name` on continuation
/// deltas; some instead send them again as empty strings. Empty values are
/// not authoritative — they must not overwrite the id or name captured
/// from the first delta.
fn accumulate_tool_call_delta<'a>(
    tool_calls: &'a mut HashMap<usize, ToolCallAccumulator>,
    call: &DeltaToolCall,
) -> &'a mut ToolCallAccumulator {
    let index = call.index.unwrap_or(0);
    let acc = tool_calls.entry(index).or_default();
    if let Some(id) = &call.id
        && !id.is_empty()
    {
        acc.id = Some(id.clone());
    }
    if let Some(function) = &call.function {
        if let Some(name) = &function.name
            && !name.is_empty()
        {
            acc.name = Some(name.clone());
        }
        if let Some(args) = &function.arguments {
            acc.arguments.push_str(args);
        }
    }
    acc
}

/// Make a chat completions SSE request (single attempt).
async fn chat_completions_request(
    cfg: &Config,
    request: &ChatCompletionRequest,
) -> SseStreamResult {
    let endpoint = cfg.request_url("/chat/completions");
    let mut backend = client();

    let build_result = backend
        .post(endpoint)
        .and_then(|b| b.header(header::AUTHORIZATION.as_str(), cfg.request_auth()))
        .and_then(|b| b.header(header::USER_AGENT.as_str(), "aither-openai/0.1"))
        .and_then(|b| b.header(header::ACCEPT.as_str(), "text/event-stream"));

    let mut builder = build_result.map_err(OpenAIError::Http)?;

    if let Some(org) = &cfg.organization {
        builder = builder
            .header("OpenAI-Organization", org.clone())
            .map_err(OpenAIError::Http)?;
    }
    for (name, value) in &cfg.extra_headers {
        builder = builder
            .header(name.clone(), value.clone())
            .map_err(OpenAIError::Http)?;
    }

    request_within_idle(
        cfg.idle_timeout,
        builder.json_body(request).map_err(OpenAIError::Http)?.sse(),
    )
    .await
}

#[allow(clippy::too_many_lines)]
fn chat_completions_stream_inner(
    cfg: Arc<Config>,
    payload_messages: Vec<ChatMessagePayload>,
    snapshot: ParameterSnapshot,
    openai_tools: Option<Vec<ToolPayload>>,
) -> impl Stream<Item = Result<Event, OpenAIError>> + Send {
    let include_reasoning = snapshot.include_reasoning;

    async_stream::stream! {
        let request = ChatCompletionRequest::new(
            cfg.chat_model.clone(),
            payload_messages,
            &snapshot,
            openai_tools,
            true,
        );

        tracing::debug!(request = %serde_json::to_string_pretty(&request).unwrap_or_default(), "Sending chat completion request");

        // Make request with retry
        let sse_stream = match sse_request_with_retry(&cfg, || chat_completions_request(&cfg, &request)).await {
            Ok(stream) => stream,
            Err(e) => {
                yield Err(e);
                return;
            }
        };
        futures_lite::pin!(sse_stream);

        // Accumulate tool calls by index - streaming sends id/name first, then arguments incrementally
        let mut tool_calls: std::collections::HashMap<usize, ToolCallAccumulator> =
            std::collections::HashMap::new();
        let mut usage: Option<Usage> = None;
        loop {
            let event = match within_idle(cfg.idle_timeout, sse_stream.next()).await {
                Ok(Some(event)) => event,
                Ok(None) => break,
                Err(e) => {
                    yield Err(e);
                    return;
                }
            };
            match event {
                Ok(e) => {
                    if should_skip_event(&e) {
                        continue;
                    }
                    let data = e.text_data();
                    if data == "[DONE]" {
                        continue;
                    }
                    tracing::debug!(sse_event = %data, "Received SSE event");

                    // Check for API error response
                    if let Ok(error_obj) = serde_json::from_str::<serde_json::Value>(data)
                        && let Some(error) = error_obj.get("error") {
                            yield Err(OpenAIError::from_stream_event(error));
                            return;
                        }

                    match serde_json::from_str::<ChatCompletionChunk>(data) {
                        Ok(chunk) => {
                            if let Some(chunk_usage) = &chunk.usage {
                                usage = Some(usage_from_chat_completion(
                                    chunk_usage,
                                    Some(&cfg.prompt_excludes_cached),
                                ));
                            }
                            // Emit text events
                            for choice in &chunk.choices {
                                // Check for malformed function call
                                if let Some(ref reason) = choice.finish_reason
                                    && reason.contains("malformed_function_call") {
                                        yield Err(OpenAIError::Api("malformed function call".to_string()));
                                        return;
                                    }

                                if let Some(content) = &choice.delta.content
                                    && !content.is_empty() {
                                        yield Ok(Event::Text(content.clone()));
                                    }
                                // Emit reasoning if enabled
                                if include_reasoning
                                    && let Some(reasoning) = &choice.delta.reasoning_content
                                        && !reasoning.is_empty() {
                                            yield Ok(Event::Reasoning(reasoning.clone()));
                                        }
                                // Accumulate tool calls and emit deltas
                                if let Some(calls) = &choice.delta.tool_calls {
                                    for call in calls {
                                        let acc = accumulate_tool_call_delta(&mut tool_calls, call);
                                        // Emit incremental fragments for UI
                                        // progress; the first emission may
                                        // precede any argument bytes, so the
                                        // tool name surfaces as soon as both
                                        // id and name are known.
                                        if let (Some(id), Some(name)) = (&acc.id, &acc.name) {
                                            let fragment =
                                                acc.arguments[acc.emitted..].to_string();
                                            if !fragment.is_empty() || !acc.announced {
                                                acc.emitted = acc.arguments.len();
                                                acc.announced = true;
                                                yield Ok(Event::ToolCallDelta {
                                                    id: id.clone(),
                                                    name: name.clone(),
                                                    arguments_fragment: fragment,
                                                });
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        Err(e) => {
                            yield Err(OpenAIError::from(e));
                            return;
                        }
                    }
                }
                Err(e) => {
                    yield Err(OpenAIError::from(e));
                    return;
                }
            }
        }

        // Emit accumulated tool calls at the end
        let mut sorted_calls: Vec<_> = tool_calls.into_iter().collect();
        sorted_calls.sort_by_key(|(index, _)| *index);
        for (_, acc) in sorted_calls {
            if let (Some(id), Some(name)) = (acc.id, acc.name) {
                let arguments = if acc.arguments.is_empty() {
                    serde_json::Value::Object(serde_json::Map::default())
                } else {
                    serde_json::from_str(&acc.arguments).unwrap_or_else(|_| {
                        serde_json::Value::Object(serde_json::Map::default())
                    })
                };
                yield Ok(Event::ToolCall(ToolCall {
                    id,
                    name,
                    arguments,
                    reasoning_state: None,
                }));
            }
        }
        if let Some(final_usage) = usage {
            yield Ok(Event::Usage(final_usage));
        }
    }
}

fn responses_stream(
    cfg: Arc<Config>,
    input: Vec<ResponsesInputItem>,
    snapshot: ParameterSnapshot,
    tool_defs: Vec<aither_core::llm::tool::ToolDefinition>,
) -> impl Stream<Item = Result<Event, OpenAIError>> + Send + Unpin {
    Box::pin(responses_stream_inner(cfg, input, snapshot, tool_defs))
}

/// Accumulated function call state for Responses API streaming.
#[derive(Debug, Default)]
struct FunctionCallAccumulator {
    item_id: Option<String>,
    call_id: Option<String>,
    name: Option<String>,
    arguments: String,
    emitted: bool,
}

fn normalize_response_call_id(call_id: Option<String>, fallback: &str) -> String {
    match call_id {
        Some(call_id) if !call_id.trim().is_empty() => call_id,
        _ => fallback.to_string(),
    }
}

fn non_empty_response_id(value: Option<String>) -> Option<String> {
    value.filter(|value| !value.trim().is_empty())
}

fn fallback_response_item_id(output_index: usize) -> String {
    format!("response_output_{output_index}")
}

fn parse_tool_call_arguments(arguments: &str) -> serde_json::Value {
    if arguments.is_empty() {
        serde_json::Value::Object(serde_json::Map::default())
    } else {
        serde_json::from_str(arguments)
            .unwrap_or_else(|_| serde_json::Value::Object(serde_json::Map::default()))
    }
}

fn normalize_usage(
    prompt_tokens: Option<u32>,
    completion_tokens: Option<u32>,
    total_tokens: Option<u32>,
    reasoning_tokens: Option<u32>,
    cache_read_tokens: Option<u32>,
    cache_write_tokens: Option<u32>,
    prompt_excludes_cached: Option<&AtomicBool>,
) -> Usage {
    let cached = cache_read_tokens.unwrap_or(0);
    let written = cache_write_tokens.unwrap_or(0);
    let cache_sum = cached.saturating_add(written);
    let normalized_prompt = prompt_tokens.map(|prompt| {
        let completion = completion_tokens.unwrap_or(0);
        if cache_sum == 0 {
            return prompt;
        }
        if let Some(total) = total_tokens {
            let uncached_total = prompt.saturating_add(completion);
            if total != uncached_total {
                if total == uncached_total.saturating_add(cache_sum) {
                    if let Some(flag) = prompt_excludes_cached {
                        flag.store(true, Ordering::Relaxed);
                    }
                    return prompt.saturating_add(cache_sum);
                }
                if cached > 0 && total == uncached_total.saturating_add(cached) {
                    if let Some(flag) = prompt_excludes_cached {
                        flag.store(true, Ordering::Relaxed);
                    }
                    return prompt.saturating_add(cached);
                }
                if written > 0 && total == uncached_total.saturating_add(written) {
                    if let Some(flag) = prompt_excludes_cached {
                        flag.store(true, Ordering::Relaxed);
                    }
                    return prompt.saturating_add(written);
                }
                return prompt;
            }
            if prompt < cache_sum {
                if let Some(flag) = prompt_excludes_cached {
                    flag.store(true, Ordering::Relaxed);
                }
                return prompt.saturating_add(cache_sum);
            }
            if prompt_excludes_cached.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                return prompt.saturating_add(cache_sum);
            }
            return prompt;
        }
        if prompt < cache_sum {
            if let Some(flag) = prompt_excludes_cached {
                flag.store(true, Ordering::Relaxed);
            }
            return prompt.saturating_add(cache_sum);
        }
        if prompt_excludes_cached.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
            return prompt.saturating_add(cache_sum);
        }
        prompt
    });
    let normalized_total = match (normalized_prompt, completion_tokens) {
        (Some(prompt), Some(completion)) => total_tokens
            .map(|total| total.max(prompt.saturating_add(completion)))
            .or_else(|| Some(prompt.saturating_add(completion))),
        _ => total_tokens,
    };
    Usage {
        prompt_tokens: normalized_prompt,
        completion_tokens,
        total_tokens: normalized_total,
        reasoning_tokens,
        cache_read_tokens,
        cache_write_tokens,
        cost_usd: None,
        stop_reason: None,
    }
}

fn usage_from_chat_completion(
    raw: &ChatCompletionUsage,
    prompt_excludes_cached: Option<&AtomicBool>,
) -> Usage {
    let details = raw.prompt_tokens_details.as_ref();
    let cache_read_tokens = details
        .and_then(|details| details.cached_tokens)
        .or(raw.prompt_cache_hit_tokens);
    let cache_write_tokens = details
        .and_then(|details| details.cache_write_tokens)
        .or(raw.cache_write_tokens);
    let reasoning_tokens = raw
        .completion_tokens_details
        .as_ref()
        .and_then(|details| details.reasoning_tokens);
    normalize_usage(
        raw.prompt_tokens,
        raw.completion_tokens,
        raw.total_tokens,
        reasoning_tokens,
        cache_read_tokens,
        cache_write_tokens,
        prompt_excludes_cached,
    )
}

fn usage_from_responses(
    raw: &ResponsesUsage,
    prompt_excludes_cached: Option<&AtomicBool>,
) -> Usage {
    let details = raw.input_tokens_details.as_ref();
    let cache_read_tokens = details.and_then(|details| details.cached_tokens);
    let cache_write_tokens = details
        .and_then(|details| details.cache_write_tokens)
        .or(raw.cache_write_tokens);
    let reasoning_tokens = raw
        .output_tokens_details
        .as_ref()
        .and_then(|details| details.reasoning_tokens);
    normalize_usage(
        raw.input_tokens,
        raw.output_tokens,
        raw.total_tokens,
        reasoning_tokens,
        cache_read_tokens,
        cache_write_tokens,
        prompt_excludes_cached,
    )
}

fn mark_and_emit_done_function_call(
    function_calls: &mut HashMap<usize, FunctionCallAccumulator>,
    output_index: usize,
    item_id: Option<String>,
    response_id: String,
    call_id: Option<String>,
    name: String,
    arguments: &str,
) -> ToolCall {
    let fallback_id = non_empty_response_id(item_id.clone())
        .or_else(|| non_empty_response_id(Some(response_id.clone())))
        .unwrap_or_else(|| fallback_response_item_id(output_index));
    let resolved_call_id = normalize_response_call_id(call_id, &fallback_id);

    let acc = function_calls.entry(output_index).or_default();
    acc.item_id =
        non_empty_response_id(item_id).or_else(|| non_empty_response_id(Some(response_id)));
    acc.call_id = Some(resolved_call_id.clone());
    acc.name = Some(name.clone());
    acc.arguments.clear();
    acc.arguments.push_str(arguments);
    acc.emitted = true;

    ToolCall {
        id: resolved_call_id,
        name,
        arguments: parse_tool_call_arguments(arguments),
        reasoning_state: None,
    }
}

fn drain_pending_function_calls(
    function_calls: HashMap<usize, FunctionCallAccumulator>,
) -> Vec<ToolCall> {
    function_calls
        .into_iter()
        .filter(|(_, acc)| !acc.emitted)
        .filter_map(|(output_index, acc)| {
            let name = acc.name?;
            let fallback_id = acc
                .item_id
                .clone()
                .unwrap_or_else(|| fallback_response_item_id(output_index));
            let call_id = normalize_response_call_id(acc.call_id, &fallback_id);
            Some(ToolCall {
                id: call_id,
                name,
                arguments: parse_tool_call_arguments(&acc.arguments),
                reasoning_state: None,
            })
        })
        .collect()
}

fn validate_serialized_responses_request(request: &ResponsesRequest) -> Result<(), OpenAIError> {
    for (index, item) in request.input.iter().enumerate() {
        let call_id = match item {
            ResponsesInputItem::FunctionCall { call_id, .. }
            | ResponsesInputItem::FunctionCallOutput { call_id, .. } => Some(call_id.as_str()),
            ResponsesInputItem::Message { .. }
            | ResponsesInputItem::Reasoning { .. }
            | ResponsesInputItem::ConfigurationUpdate { .. } => None,
        };
        if let Some(call_id) = call_id
            && call_id.trim().is_empty()
        {
            let snippet = serde_json::to_string(item).map_err(OpenAIError::Json)?;
            return Err(OpenAIError::Api(format!(
                "responses request serialized blank call_id at input[{index}].call_id: {call_id:?}; item={snippet}"
            )));
        }
    }
    Ok(())
}

/// Make a responses API SSE request (single attempt).
async fn responses_request(cfg: &Config, serialized_request: &str) -> SseStreamResult {
    let endpoint = cfg.request_url("/responses");
    let mut backend = client();

    let build_result = backend
        .post(endpoint)
        .and_then(|b| b.header(header::AUTHORIZATION.as_str(), cfg.request_auth()))
        .and_then(|b| b.header(header::CONTENT_TYPE.as_str(), "application/json"))
        .and_then(|b| b.header(header::USER_AGENT.as_str(), "aither-openai/0.1"))
        .and_then(|b| b.header(header::ACCEPT.as_str(), "text/event-stream"));

    let mut builder = build_result.map_err(OpenAIError::Http)?;

    if let Some(org) = &cfg.organization {
        builder = builder
            .header("OpenAI-Organization", org.clone())
            .map_err(OpenAIError::Http)?;
    }
    for (name, value) in &cfg.extra_headers {
        builder = builder
            .header(name.clone(), value.clone())
            .map_err(OpenAIError::Http)?;
    }

    match request_within_idle(
        cfg.idle_timeout,
        builder
            .bytes_body(serialized_request.as_bytes().to_vec())
            .sse(),
    )
    .await
    {
        Ok(stream) => Ok(stream),
        Err(error) => {
            if error.to_string().contains("call_id") {
                return Err(OpenAIError::Api(format!(
                    "{error}\nSerialized responses request: {serialized_request}"
                )));
            }
            Err(error)
        }
    }
}

#[allow(clippy::too_many_lines, clippy::collapsible_match)]
fn responses_stream_inner(
    cfg: Arc<Config>,
    input: Vec<ResponsesInputItem>,
    snapshot: ParameterSnapshot,
    tool_defs: Vec<aither_core::llm::tool::ToolDefinition>,
) -> impl Stream<Item = Result<Event, OpenAIError>> + Send {
    let include_reasoning = snapshot.include_reasoning;

    async_stream::stream! {
        let mut response_tools = convert_responses_tools(tool_defs);
        let allow_builtins = matches!(
            snapshot.tool_choice,
            ToolChoice::Auto | ToolChoice::Required | ToolChoice::None
        );
        if allow_builtins {
            let native_tools = snapshot.openai_tools.clone();
            if snapshot.websearch || native_tools.web_search.is_some() {
                let tool = native_tools.web_search.unwrap_or_default();
                response_tools.push(ResponsesTool::from(tool));
            }
            for tool in native_tools.file_search {
                response_tools.push(ResponsesTool::from(tool));
            }
            if snapshot.code_execution || native_tools.code_interpreter.is_some() {
                let tool = native_tools.code_interpreter.unwrap_or_default();
                response_tools.push(ResponsesTool::from(tool));
            }
            if let Some(tool) = native_tools.image_generation {
                response_tools.push(ResponsesTool::from(tool));
            }
            for tool in native_tools.mcp {
                response_tools.push(ResponsesTool::from(tool));
            }
            if let Some(tool) = native_tools.computer_use {
                response_tools.push(ResponsesTool::from(tool));
            }
        }
        let response_tools = if response_tools.is_empty() {
            None
        } else {
            Some(response_tools)
        };
        let has_tools = response_tools.is_some();
        let tool_choice = responses_tool_choice(&snapshot, has_tools);

        let mut request = ResponsesRequest::new(
            cfg.chat_model.clone(),
            input,
            &snapshot,
            response_tools,
            tool_choice,
            true, // stream: true
        );
        request.store = cfg.store;
        if let Err(err) = validate_serialized_responses_request(&request) {
            yield Err(err);
            return;
        }
        let serialized_request = match serde_json::to_string(&request) {
            Ok(json) => json,
            Err(err) => {
                yield Err(OpenAIError::Json(err));
                return;
            }
        };

        tracing::debug!(request = %serialized_request, "Sending responses request");

        // Make request with retry
        let sse_stream = match sse_request_with_retry(&cfg, || responses_request(&cfg, &serialized_request)).await {
            Ok(stream) => stream,
            Err(e) => {
                yield Err(e);
                return;
            }
        };
        futures_lite::pin!(sse_stream);

        // Accumulate function calls by output_index because provider item identifiers can be
        // absent or empty on some streamed events.
        let mut function_calls: HashMap<usize, FunctionCallAccumulator> = HashMap::new();
        let mut usage: Option<Usage> = None;
        let mut usage_emitted = false;

        loop {
            let event = match within_idle(cfg.idle_timeout, sse_stream.next()).await {
                Ok(Some(event)) => event,
                Ok(None) => {
                    yield Err(zenwave::BodyError::Io(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "Responses stream ended before a terminal event",
                    )).into());
                    return;
                }
                Err(e) => {
                    yield Err(e);
                    return;
                }
            };
            match event {
                Ok(e) => {
                    if should_skip_event(&e) {
                        continue;
                    }
                    let data = e.text_data();
                    if data == "[DONE]" {
                        break;
                    }
                    tracing::trace!(sse_event = %data, "Received Responses API SSE event");

                    // Check for API error response
                    if let Ok(error_obj) = serde_json::from_str::<serde_json::Value>(data)
                        && let Some(error) = error_obj.get("error") {
                            let mut event_error = OpenAIError::from_stream_event(error);
                            if let OpenAIError::StreamEvent { message, .. } = &mut event_error
                                && message.contains("call_id")
                            {
                                *message = format!(
                                    "{message}\nSerialized responses request: {serialized_request}"
                                );
                            }
                            yield Err(event_error);
                            return;
                        }

                    match serde_json::from_str::<ResponsesStreamEvent>(data) {
                        Ok(stream_event) => {
                            match stream_event {
                                ResponsesStreamEvent::ResponseCreated { response } => {
                                    if let Some(meta) = response.and_then(|resp| resp.usage) {
                                        usage = Some(usage_from_responses(
                                            &meta,
                                            Some(&cfg.prompt_excludes_cached),
                                        ));
                                    }
                                }
                                ResponsesStreamEvent::OutputTextDelta { delta, .. } => {
                                    if !delta.is_empty() {
                                        yield Ok(Event::Text(delta));
                                    }
                                }
                                ResponsesStreamEvent::ReasoningTextDelta { delta, .. } |
                                ResponsesStreamEvent::ReasoningSummaryTextDelta { delta, .. } => {
                                    if include_reasoning && !delta.is_empty() {
                                        yield Ok(Event::Reasoning(delta));
                                    }
                                }
                                ResponsesStreamEvent::OutputItemAdded { item, item_id, output_index } => {
                                    if let Some(event) = builtin_call_event(&item) {
                                        yield Ok(event);
                                    }
                                    // When a function_call item is added, capture id and name
                                    if let ResponsesOutputItem::FunctionCall { id, call_id, name, .. } = item {
                                        let fallback_id = non_empty_response_id(item_id.clone())
                                            .or_else(|| non_empty_response_id(Some(id.clone())))
                                            .unwrap_or_else(|| fallback_response_item_id(output_index));
                                        let acc = function_calls.entry(output_index).or_default();
                                        acc.item_id = non_empty_response_id(item_id)
                                            .or_else(|| non_empty_response_id(Some(id)));
                                        acc.call_id = Some(normalize_response_call_id(call_id, &fallback_id));
                                        acc.name = Some(name.clone());
                                        // Emit initial delta with tool name
                                        if let Some(ref call_id) = acc.call_id {
                                            yield Ok(Event::ToolCallDelta {
                                                id: call_id.clone(),
                                                name,
                                                arguments_fragment: String::new(),
                                            });
                                        }
                                    }
                                }
                                ResponsesStreamEvent::FunctionCallArgumentsDelta { delta, output_index, .. } => {
                                    let acc = function_calls.entry(output_index).or_default();
                                    acc.arguments.push_str(&delta);
                                    // Emit the wire delta verbatim for UI progress
                                    if let (Some(call_id), Some(name)) = (&acc.call_id, &acc.name) {
                                        yield Ok(Event::ToolCallDelta {
                                            id: call_id.clone(),
                                            name: name.clone(),
                                            arguments_fragment: delta,
                                        });
                                    }
                                }
                                ResponsesStreamEvent::FunctionCallArgumentsDone { arguments, output_index, .. } => {
                                    let acc = function_calls.entry(output_index).or_default();
                                    acc.arguments = arguments;
                                }
                                ResponsesStreamEvent::OutputItemDone { item, item_id, output_index } => {
                                    if let Some(event) = builtin_result_event(&item) {
                                        yield Ok(event);
                                    }
                                    // Emit function call when item is done
                                    if let ResponsesOutputItem::FunctionCall { id, call_id, name, arguments } = item {
                                        let tool_call = mark_and_emit_done_function_call(
                                            &mut function_calls,
                                            output_index,
                                            item_id,
                                            id,
                                            call_id,
                                            name,
                                            &arguments,
                                        );
                                        yield Ok(Event::ToolCall(tool_call));
                                    } else if let ResponsesOutputItem::Reasoning {
                                        id,
                                        summary,
                                        encrypted_content,
                                    } = item
                                    {
                                        // Only encrypted reasoning is replayable;
                                        // a summary alone cannot be verified.
                                        if let Some(encrypted) = encrypted_content {
                                            let summary_items: Vec<_> = summary
                                                .iter()
                                                .filter_map(|part| match part {
                                                    ResponsesReasoningSummary::SummaryText { text } => {
                                                        Some(serde_json::json!({
                                                            "type": "summary_text",
                                                            "text": text,
                                                        }))
                                                    }
                                                    ResponsesReasoningSummary::Other => None,
                                                })
                                                .collect();
                                            let payload = serde_json::json!({
                                                "type": "reasoning",
                                                "id": id,
                                                "summary": summary_items,
                                                "encrypted_content": encrypted,
                                            });
                                            yield Ok(Event::ReasoningState(ReasoningState::new(
                                                PROVIDER_NAME,
                                                payload.to_string(),
                                            )));
                                        }
                                    }
                                }
                                ResponsesStreamEvent::ResponseCompleted { response } => {
                                    if let Some(meta) = response.usage {
                                        let final_usage = usage_from_responses(
                                            &meta,
                                            Some(&cfg.prompt_excludes_cached),
                                        );
                                        usage = Some(final_usage.clone());
                                        yield Ok(Event::Usage(final_usage));
                                        usage_emitted = true;
                                    }
                                    break;
                                }
                                ResponsesStreamEvent::ResponseIncomplete { response } => {
                                    let mut final_usage = response
                                        .usage
                                        .as_ref()
                                        .map(|meta| {
                                            usage_from_responses(
                                                meta,
                                                Some(&cfg.prompt_excludes_cached),
                                            )
                                        })
                                        .or_else(|| usage.take())
                                        .unwrap_or_default();
                                    final_usage.stop_reason = response
                                        .incomplete_details
                                        .and_then(|details| details.reason)
                                        .filter(|reason| !reason.is_empty())
                                        .or_else(|| Some("incomplete".to_string()));
                                    usage = Some(final_usage.clone());
                                    yield Ok(Event::Usage(final_usage));
                                    usage_emitted = true;
                                    break;
                                }
                                ResponsesStreamEvent::ResponseFailed { response } => {
                                    let (code, message) = response
                                        .and_then(|response| response.error)
                                        .map_or((None, None), |e| (e.code, e.message));
                                    yield Err(responses_event_error(
                                        code,
                                        message.unwrap_or_else(|| "Response failed".to_string()),
                                        &serialized_request,
                                    ));
                                    return;
                                }
                                ResponsesStreamEvent::Error { message, code } => {
                                    yield Err(responses_event_error(
                                        code,
                                        message.unwrap_or_else(|| "Unknown error".to_string()),
                                        &serialized_request,
                                    ));
                                    return;
                                }
                                // Ignore other events
                                _ => {}
                            }
                        }
                        Err(e) => {
                            yield Err(OpenAIError::from(e));
                            return;
                        }
                    }
                }
                Err(e) => {
                    yield Err(OpenAIError::from(e));
                    return;
                }
            }
        }

        // Emit any remaining accumulated function calls (fallback if OutputItemDone wasn't received)
        for tool_call in drain_pending_function_calls(function_calls) {
            yield Ok(Event::ToolCall(tool_call));
        }
        if !usage_emitted && let Some(final_usage) = usage {
            yield Ok(Event::Usage(final_usage));
        }
    }
}

/// Start event for a provider-executed (hosted) tool item, when the output
/// item is one we model — the provider runs it, no consumer execution.
/// The error a Responses `error` or `response.failed` event reports, keeping
/// its `code` so the failure classifies (a mid-stream `rate_limit_exceeded`
/// is transient). A `call_id` complaint carries the request that caused it.
fn responses_event_error(
    code: Option<String>,
    message: String,
    serialized_request: &str,
) -> OpenAIError {
    let message = if message.contains("call_id") {
        format!("{message}\nSerialized responses request: {serialized_request}")
    } else {
        message
    };
    OpenAIError::StreamEvent {
        error_type: None,
        code,
        message,
    }
}

fn builtin_call_event(item: &ResponsesOutputItem) -> Option<Event> {
    let (id, tool, detail) = match item {
        ResponsesOutputItem::WebSearchCall { id, action, .. } => (
            id.as_str(),
            "web_search",
            action
                .as_ref()
                .and_then(|action| {
                    action
                        .get("query")
                        .or_else(|| action.get("url"))
                        .and_then(serde_json::Value::as_str)
                })
                .unwrap_or_default()
                .to_string(),
        ),
        ResponsesOutputItem::FileSearchCall { id, queries, .. } => {
            (id.as_str(), "file_search", queries.join(", "))
        }
        ResponsesOutputItem::CodeInterpreterCall { id, code, .. } => (
            id.as_str(),
            "code_interpreter",
            code.clone().unwrap_or_default(),
        ),
        _ => return None,
    };
    Some(Event::builtin_call(id, tool, detail))
}

/// Completion event for a provider-executed (hosted) tool item.
fn builtin_result_event(item: &ResponsesOutputItem) -> Option<Event> {
    let (id, tool, result) = match item {
        ResponsesOutputItem::WebSearchCall { id, status, action } => {
            let detail = action.as_ref().and_then(|action| {
                action
                    .get("query")
                    .or_else(|| action.get("url"))
                    .and_then(serde_json::Value::as_str)
            });
            let result = detail.map_or_else(
                || status.clone().unwrap_or_else(|| "completed".to_string()),
                |detail| format!("\"{detail}\""),
            );
            (id.as_str(), "web_search", result)
        }
        ResponsesOutputItem::FileSearchCall {
            id,
            queries,
            results,
            status,
        } => {
            let count = results.as_ref().map_or_else(
                || status.clone().unwrap_or_else(|| "completed".to_string()),
                |results| format!("{} results", results.len()),
            );
            (
                id.as_str(),
                "file_search",
                format!("{count} for {}", queries.join(", ")),
            )
        }
        ResponsesOutputItem::CodeInterpreterCall { id, status, code } => {
            let result = code
                .clone()
                .unwrap_or_else(|| status.clone().unwrap_or_else(|| "completed".to_string()));
            (id.as_str(), "code_interpreter", result)
        }
        _ => return None,
    };
    Some(Event::builtin_result(id, tool, result))
}

#[cfg(test)]
mod tests {
    /// With the `tokenizer` feature a published-family model counts in
    /// process: `Local`, exact `count_text`, `count_tokens` on the whole
    /// request.
    #[cfg(feature = "tokenizer")]
    #[tokio::test]
    async fn a_published_family_model_counts_locally() {
        let client = OpenAI::builder("key").model("gpt-4o").build();
        assert_eq!(client.token_counting(), TokenCounting::Local);
        assert_eq!(client.count_text("hello world"), Some(2));
        let request = LLMRequest::new(vec![aither_core::llm::Message::user("hello world")]);
        let counted = client
            .count_tokens(&request)
            .await
            .expect("count succeeds")
            .expect("the model counts");
        // 3 message framing + 2 text + 3 reply primer.
        assert_eq!(counted, 8);
    }

    /// An unmapped model keeps the defaults: no counting at all.
    #[cfg(feature = "tokenizer")]
    #[tokio::test]
    async fn an_unmapped_model_does_not_count() {
        let client = OpenAI::builder("key")
            .model("unregistered-stub-model")
            .build();
        assert_eq!(client.token_counting(), TokenCounting::None);
        assert_eq!(client.count_text("hello world"), None);
    }

    use super::*;
    use crate::response::{
        ChatCompletionTokensDetails, ChatCompletionUsage, ChatPromptTokensDetails,
        DeltaToolFunction, ResponsesUsage,
    };
    use std::time::Duration;

    fn chat_delta(id: Option<&str>, name: Option<&str>, arguments: &str) -> DeltaToolCall {
        DeltaToolCall {
            index: Some(0),
            id: id.map(str::to_string),
            function: Some(DeltaToolFunction {
                name: name.map(str::to_string),
                arguments: Some(arguments.to_string()),
            }),
        }
    }

    #[test]
    fn chat_tool_call_accumulates_name_and_arguments() {
        let mut tool_calls = HashMap::new();
        accumulate_tool_call_delta(
            &mut tool_calls,
            &chat_delta(Some("call_1"), Some("search"), ""),
        );
        accumulate_tool_call_delta(&mut tool_calls, &chat_delta(None, None, "{\"q\":"));
        accumulate_tool_call_delta(&mut tool_calls, &chat_delta(None, None, "\"rust\"}"));

        let acc = &tool_calls[&0];
        assert_eq!(acc.id.as_deref(), Some("call_1"));
        assert_eq!(acc.name.as_deref(), Some("search"));
        assert_eq!(acc.arguments, "{\"q\":\"rust\"}");
    }

    #[test]
    fn chat_tool_call_empty_delta_fields_do_not_overwrite() {
        let mut tool_calls = HashMap::new();
        accumulate_tool_call_delta(
            &mut tool_calls,
            &chat_delta(Some("call_1"), Some("search"), ""),
        );
        // Some compatible servers repeat `id`/`name` as empty strings on
        // every continuation delta instead of omitting them.
        accumulate_tool_call_delta(&mut tool_calls, &chat_delta(Some(""), Some(""), "{\"q\":"));
        accumulate_tool_call_delta(
            &mut tool_calls,
            &chat_delta(Some(""), Some(""), "\"rust\"}"),
        );

        let acc = &tool_calls[&0];
        assert_eq!(acc.id.as_deref(), Some("call_1"));
        assert_eq!(acc.name.as_deref(), Some("search"));
        assert_eq!(acc.arguments, "{\"q\":\"rust\"}");
    }

    #[test]
    fn done_function_call_is_not_emitted_twice() {
        let mut function_calls = HashMap::new();
        let emitted = mark_and_emit_done_function_call(
            &mut function_calls,
            1,
            Some("item_1".to_string()),
            "item_1".to_string(),
            Some("call_1".to_string()),
            "search".to_string(),
            r#"{"q":"rust"}"#,
        );
        assert_eq!(emitted.id, "call_1");
        assert_eq!(emitted.name, "search");
        assert_eq!(drain_pending_function_calls(function_calls).len(), 0);
    }

    #[test]
    fn pending_function_call_is_emitted_once_via_fallback() {
        let mut function_calls = HashMap::new();
        function_calls.insert(
            2,
            FunctionCallAccumulator {
                item_id: Some("item_2".to_string()),
                call_id: Some("call_2".to_string()),
                name: Some("lookup".to_string()),
                arguments: r#"{"id":42}"#.to_string(),
                emitted: false,
            },
        );
        let pending = drain_pending_function_calls(function_calls);
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].id, "call_2");
        assert_eq!(pending[0].name, "lookup");
    }

    #[test]
    fn empty_done_call_id_falls_back_to_item_id() {
        let mut function_calls = HashMap::new();
        let emitted = mark_and_emit_done_function_call(
            &mut function_calls,
            3,
            Some("item_3".to_string()),
            "item_3".to_string(),
            Some(String::new()),
            "search".to_string(),
            r#"{"q":"terminal first"}"#,
        );
        assert_eq!(emitted.id, "item_3");
    }

    #[test]
    fn empty_pending_call_id_falls_back_to_item_id() {
        let mut function_calls = HashMap::new();
        function_calls.insert(
            4,
            FunctionCallAccumulator {
                item_id: Some("item_4".to_string()),
                call_id: Some("   ".to_string()),
                name: Some("lookup".to_string()),
                arguments: r#"{"id":7}"#.to_string(),
                emitted: false,
            },
        );
        let pending = drain_pending_function_calls(function_calls);
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].id, "item_4");
        assert_eq!(pending[0].name, "lookup");
    }

    #[test]
    fn empty_stream_identifiers_fall_back_to_output_index() {
        let mut function_calls = HashMap::new();
        function_calls.insert(
            12,
            FunctionCallAccumulator {
                item_id: None,
                call_id: None,
                name: None,
                arguments: r#"{"q":"may"}"#.to_string(),
                emitted: false,
            },
        );
        let emitted = mark_and_emit_done_function_call(
            &mut function_calls,
            12,
            None,
            String::new(),
            Some(String::new()),
            "search".to_string(),
            r#"{"q":"may"}"#,
        );
        assert_eq!(emitted.id, "response_output_12");
    }

    #[test]
    fn serialized_responses_request_rejects_empty_call_id() {
        let snapshot = ParameterSnapshot::from(&aither_core::llm::model::Parameters::default());
        let request = ResponsesRequest::new(
            "gpt-5.4".to_string(),
            vec![ResponsesInputItem::FunctionCall {
                kind: "function_call",
                call_id: String::new(),
                name: "search".to_string(),
                arguments: "{}".to_string(),
            }],
            &snapshot,
            None,
            responses_tool_choice(&snapshot, false),
            false,
        );

        let error = validate_serialized_responses_request(&request)
            .expect_err("empty serialized call_id must fail");
        assert!(
            error.to_string().contains("input[0]"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn serialized_responses_request_rejects_whitespace_call_id() {
        let snapshot = ParameterSnapshot::from(&aither_core::llm::model::Parameters::default());
        let request = ResponsesRequest::new(
            "gpt-5.4".to_string(),
            vec![ResponsesInputItem::FunctionCallOutput {
                kind: "function_call_output",
                call_id: "   ".to_string(),
                output: crate::request::ResponsesMessageContent::Text("{}".to_string()),
            }],
            &snapshot,
            None,
            responses_tool_choice(&snapshot, false),
            false,
        );

        let error = validate_serialized_responses_request(&request)
            .expect_err("whitespace serialized call_id must fail");
        assert!(
            error.to_string().contains("blank call_id"),
            "unexpected error: {error}"
        );
    }

    /// Serves a single fixed HTTP response on a loopback address.
    fn serve_once(body: &'static str) -> String {
        use std::io::{Read, Write};

        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind stub server");
        let addr = listener.local_addr().expect("stub server address");
        std::thread::spawn(move || {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let mut request = Vec::new();
            let mut chunk = [0u8; 4096];
            // Read until the request headers are complete; the stub has no body to consume.
            while !request.windows(4).any(|w| w == b"\r\n\r\n") {
                let Ok(n) = stream.read(&mut chunk) else {
                    return;
                };
                if n == 0 {
                    return;
                }
                request.extend_from_slice(&chunk[..n]);
            }
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len(),
            );
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
        });
        format!("http://{addr}")
    }

    /// Per-message effort is `OpenAI`'s own Responses API's, on the
    /// generations the registry lists.
    #[test]
    fn per_message_effort_is_the_responses_apis_on_the_listed_models() {
        let model = |name: &str| OpenAI::builder("key").model(name).build();
        assert!(takes_per_message_effort(&model("gpt-6-sol").config()));
        assert!(!takes_per_message_effort(&model("gpt-5").config()));
        assert!(!takes_per_message_effort(
            &model("gpt-6-sol")
                .with_api(ApiKind::ChatCompletions)
                .config()
        ));
        assert!(!takes_per_message_effort(
            &model("gpt-6-sol")
                .with_base_url(OPENROUTER_BASE_URL)
                .config()
        ));
    }

    #[tokio::test]
    async fn profile_errors_when_context_length_is_unknown() {
        // aither#181: a /models listing without context_length, for a model
        // the aither-models registry does not know, must surface an error
        // instead of silently assuming a context window.
        let base_url = serve_once(
            r#"{"object":"list","data":[{"id":"unregistered-stub-model","object":"model","created":1,"owned_by":"stub"}]}"#,
        );
        let model = OpenAI::builder("test-key")
            .base_url(base_url)
            .model("unregistered-stub-model")
            .build();

        let err = model
            .profile()
            .await
            .expect_err("profile must fail when the context window is unknown");
        let message = err.to_string();
        assert!(
            message.contains("unregistered-stub-model"),
            "error must name the model: {message}"
        );
        assert!(
            message.contains("/models"),
            "error must name the endpoint that was asked: {message}"
        );
    }

    #[tokio::test]
    async fn the_idle_timeout_bounds_a_wait_that_never_ends() {
        let timeout = within_idle(
            Duration::from_millis(20),
            futures_lite::future::pending::<()>(),
        )
        .await;
        assert!(matches!(
            timeout,
            Err(OpenAIError::IdleTimeout { idle }) if idle == Duration::from_millis(20)
        ));
    }

    #[test]
    fn the_idle_timeout_defaults_to_ninety_seconds() {
        assert_eq!(
            OpenAI::new("key").config().idle_timeout,
            Duration::from_secs(90)
        );
        assert_eq!(
            OpenAI::builder("key")
                .idle_timeout(Duration::from_secs(7))
                .build()
                .config()
                .idle_timeout,
            Duration::from_secs(7)
        );
        assert_eq!(
            OpenAI::new("key")
                .with_idle_timeout(Duration::from_secs(5))
                .config()
                .idle_timeout,
            Duration::from_secs(5)
        );
    }

    /// One step of a scripted server connection.
    enum Step {
        /// Write these bytes.
        Send(String),
        /// Wait before the next step.
        Pause(Duration),
        /// Keep the connection open without writing until the client closes it.
        Hold,
    }

    const SSE_HEAD: &str =
        "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n";

    /// A server that answers its n-th connection with the n-th script, then
    /// closes it (after the last step, unless that step is `Hold`).
    fn serve_scripted(scripts: Vec<Vec<Step>>) -> String {
        use std::io::{Read, Write};

        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind stub server");
        let addr = listener.local_addr().expect("stub server address");
        std::thread::spawn(move || {
            for script in scripts {
                let Ok((mut stream, _)) = listener.accept() else {
                    return;
                };
                std::thread::spawn(move || {
                    let mut request = Vec::new();
                    let mut chunk = [0_u8; 4096];
                    // Read the headers and the declared body, so closing the
                    // connection never resets it under unread request bytes.
                    let body_end = loop {
                        let Ok(n) = stream.read(&mut chunk) else {
                            return;
                        };
                        if n == 0 {
                            return;
                        }
                        request.extend_from_slice(&chunk[..n]);
                        if let Some(head_end) = request.windows(4).position(|w| w == b"\r\n\r\n") {
                            let head = String::from_utf8_lossy(&request[..head_end]).to_lowercase();
                            let length = head
                                .lines()
                                .find_map(|line| line.strip_prefix("content-length:"))
                                .and_then(|value| value.trim().parse::<usize>().ok())
                                .unwrap_or(0);
                            break head_end + 4 + length;
                        }
                    };
                    while request.len() < body_end {
                        let Ok(n) = stream.read(&mut chunk) else {
                            return;
                        };
                        if n == 0 {
                            return;
                        }
                        request.extend_from_slice(&chunk[..n]);
                    }
                    for step in script {
                        match step {
                            Step::Send(bytes) => {
                                if stream.write_all(bytes.as_bytes()).is_err()
                                    || stream.flush().is_err()
                                {
                                    return;
                                }
                            }
                            Step::Pause(duration) => std::thread::sleep(duration),
                            Step::Hold => while stream.read(&mut chunk).is_ok_and(|n| n > 0) {},
                        }
                    }
                });
            }
        });
        format!("http://{addr}")
    }

    /// The scripted client's idle timeout: short enough to keep the timeout
    /// tests quick, long enough that a loaded CI runner never stretches a
    /// scripted gap past it.
    const TEST_IDLE: Duration = Duration::from_secs(1);

    /// A client on `api` against `base_url`, with the [`TEST_IDLE`] timeout.
    fn scripted_client(api: ApiKind, base_url: String, retry: RetryPolicy) -> OpenAI {
        OpenAI::builder("key")
            .base_url(base_url)
            .idle_timeout(TEST_IDLE)
            .retry(retry)
            .build()
            .with_api(api)
    }

    /// An SSE event carrying `text`, in the wire format of `api`.
    fn text_event(api: ApiKind, text: &str) -> String {
        match api {
            ApiKind::ChatCompletions => format!(
                "data: {}\n\n",
                serde_json::json!({"choices": [{"index": 0, "delta": {"content": text}}]})
            ),
            ApiKind::Responses => format!(
                "data: {}\n\n",
                serde_json::json!({"type": "response.output_text.delta", "delta": text})
            ),
        }
    }

    const BOTH_APIS: [ApiKind; 2] = [ApiKind::ChatCompletions, ApiKind::Responses];

    fn retry_once() -> RetryPolicy {
        RetryPolicy {
            max_retries: 1,
            initial_delay: Duration::from_millis(10),
            max_delay: Duration::from_millis(10),
            multiplier: 1,
        }
    }

    #[tokio::test]
    async fn a_server_that_never_answers_fails_the_attempt_with_idle_timeout() {
        for api in BOTH_APIS {
            let url = serve_scripted(vec![vec![Step::Hold]]);
            let client = scripted_client(api, url, RetryPolicy::none());
            let stream = client.respond(oneshot("system", "hello"));
            futures_lite::pin!(stream);
            let error = stream
                .next()
                .await
                .expect("stream yields")
                .expect_err("the server never answers");
            assert!(
                matches!(error, OpenAIError::IdleTimeout { idle } if idle == TEST_IDLE),
                "{api:?}: {error}"
            );
            assert_eq!(
                error.failure().kind,
                aither_core::llm::FailureKind::Network,
                "{api:?}"
            );
            assert!(stream.next().await.is_none(), "{api:?}: the stream ends");
        }
    }

    #[tokio::test]
    async fn an_attempt_that_is_never_answered_is_retried() {
        for api in BOTH_APIS {
            let answer = vec![
                Step::Send(SSE_HEAD.to_string()),
                Step::Send(text_event(api, "again")),
            ];
            let url = serve_scripted(vec![vec![Step::Hold], answer]);
            let client = scripted_client(api, url, retry_once());
            let stream = client.respond(oneshot("system", "hello"));
            futures_lite::pin!(stream);
            let first = stream
                .next()
                .await
                .expect("stream yields")
                .expect("the retry is answered");
            assert!(
                matches!(&first, Event::Text(text) if text == "again"),
                "{api:?}: {first:?}"
            );
        }
    }

    #[tokio::test]
    async fn a_stream_that_goes_silent_ends_with_idle_timeout() {
        for api in BOTH_APIS {
            let url = serve_scripted(vec![vec![
                Step::Send(SSE_HEAD.to_string()),
                Step::Send(text_event(api, "hi")),
                Step::Hold,
            ]]);
            let client = scripted_client(api, url, RetryPolicy::none());
            let stream = client.respond(oneshot("system", "hello"));
            futures_lite::pin!(stream);
            let first = stream
                .next()
                .await
                .expect("stream yields")
                .expect("the first event arrives");
            assert!(
                matches!(&first, Event::Text(text) if text == "hi"),
                "{api:?}: {first:?}"
            );
            let error = stream
                .next()
                .await
                .expect("stream yields")
                .expect_err("the stream goes silent");
            assert!(
                matches!(error, OpenAIError::IdleTimeout { .. }),
                "{api:?}: {error}"
            );
            assert!(stream.next().await.is_none(), "{api:?}: the stream ends");
        }
    }

    #[tokio::test]
    async fn a_stream_that_keeps_sending_is_not_cut() {
        const EVENTS: usize = 30;
        const GAP: Duration = Duration::from_millis(50);
        for api in BOTH_APIS {
            // 30 events 50 ms apart run past the idle timeout while each gap
            // stays a twentieth of it.
            let mut script = vec![Step::Send(SSE_HEAD.to_string())];
            for _ in 0..EVENTS {
                script.push(Step::Send(text_event(api, "x")));
                script.push(Step::Pause(GAP));
            }
            script.push(Step::Send("data: [DONE]\n\n".to_string()));
            let url = serve_scripted(vec![script]);
            let client = scripted_client(api, url, RetryPolicy::none());
            let started = std::time::Instant::now();
            let stream = client.respond(oneshot("system", "hello"));
            futures_lite::pin!(stream);
            let mut texts = 0;
            while let Some(event) = stream.next().await {
                if let Event::Text(_) = event.expect("a stream that keeps sending is never cut") {
                    texts += 1;
                }
            }
            assert_eq!(texts, EVENTS, "{api:?}");
            assert!(started.elapsed() > TEST_IDLE, "{api:?}");
        }
    }

    /// A rate limit reported after the stream started is transient, on every
    /// event that can carry it: the Responses `error` and `response.failed`
    /// events and the chat-completions error object.
    #[tokio::test]
    async fn a_rate_limit_reported_mid_stream_is_transient() {
        let message = "Reached request rate limit. Your limit will reset in 4 seconds.";
        let error = serde_json::json!({"code": "rate_limit_exceeded", "message": message});
        let cases = [
            (
                ApiKind::Responses,
                serde_json::json!({"type": "error", "code": "rate_limit_exceeded", "message": message}),
            ),
            (
                ApiKind::Responses,
                serde_json::json!({
                    "type": "response.failed",
                    "response": {"status": "failed", "error": error},
                }),
            ),
            (
                ApiKind::ChatCompletions,
                serde_json::json!({"error": error}),
            ),
        ];
        for (api, event) in cases {
            let url = serve_scripted(vec![vec![
                Step::Send(SSE_HEAD.to_string()),
                Step::Send(text_event(api, "hi")),
                Step::Send(format!("data: {event}\n\n")),
            ]]);
            let client = scripted_client(api, url, RetryPolicy::none());
            let stream = client.respond(oneshot("system", "hello"));
            futures_lite::pin!(stream);
            let first = stream
                .next()
                .await
                .expect("stream yields")
                .expect("the first event arrives");
            assert!(
                matches!(&first, Event::Text(text) if text == "hi"),
                "{event}"
            );
            let error = stream
                .next()
                .await
                .expect("stream yields")
                .expect_err("the stream reports the rate limit");
            assert_eq!(
                error.failure().kind,
                aither_core::llm::FailureKind::Transient,
                "{event}: {error}"
            );
            assert!(error.to_string().contains(message), "{event}: {error}");
        }
    }

    #[tokio::test]
    async fn a_models_request_that_never_answers_fails_with_idle_timeout() {
        let url = serve_scripted(vec![vec![Step::Hold]]);
        let client = scripted_client(ApiKind::Responses, url, RetryPolicy::none());
        let error = fetch_model_context_length(&client.config())
            .await
            .expect_err("the server never answers");
        assert!(matches!(error, OpenAIError::IdleTimeout { .. }), "{error}");
    }

    #[test]
    fn chat_usage_mapping_keeps_reasoning_and_cache_tokens() {
        let usage = ChatCompletionUsage {
            prompt_tokens: Some(11),
            completion_tokens: Some(7),
            total_tokens: Some(18),
            prompt_tokens_details: Some(ChatPromptTokensDetails {
                cached_tokens: Some(3),
                cache_write_tokens: Some(2),
            }),
            completion_tokens_details: Some(ChatCompletionTokensDetails {
                reasoning_tokens: Some(2),
            }),
            prompt_cache_hit_tokens: None,
            cache_write_tokens: None,
        };
        let mapped = usage_from_chat_completion(&usage, None);
        assert_eq!(mapped.prompt_tokens, Some(11));
        assert_eq!(mapped.completion_tokens, Some(7));
        assert_eq!(mapped.total_tokens, Some(18));
        assert_eq!(mapped.reasoning_tokens, Some(2));
        assert_eq!(mapped.cache_read_tokens, Some(3));
        assert_eq!(mapped.cache_write_tokens, Some(2));
    }

    #[test]
    fn responses_usage_mapping_keeps_reasoning_and_cache_tokens() {
        // Shape of `ResponseUsage` in OpenAI's OpenAPI spec.
        let usage: ResponsesUsage = serde_json::from_value(serde_json::json!({
            "input_tokens": 19,
            "input_tokens_details": { "cached_tokens": 4, "cache_creation_tokens": 6 },
            "output_tokens": 5,
            "output_tokens_details": { "reasoning_tokens": 1 },
            "total_tokens": 24
        }))
        .expect("deserialize Responses usage");
        let mapped = usage_from_responses(&usage, None);
        assert_eq!(mapped.prompt_tokens, Some(19));
        assert_eq!(mapped.completion_tokens, Some(5));
        assert_eq!(mapped.total_tokens, Some(24));
        assert_eq!(mapped.reasoning_tokens, Some(1));
        assert_eq!(mapped.cache_read_tokens, Some(4));
        assert_eq!(mapped.cache_write_tokens, Some(6));
    }

    #[test]
    fn custom_responses_usage_normalizes_excluded_cache_tokens_across_turns() {
        let excludes_cached = AtomicBool::new(false);

        // Inclusive custom Responses proxy (like CLIProxyAPI gpt-5.6-sol): untouched.
        let inclusive: ResponsesUsage = serde_json::from_value(serde_json::json!({
            "input_tokens": 8781,
            "input_tokens_details": { "cached_tokens": 8758, "cache_write_tokens": 20 },
            "output_tokens": 5,
            "total_tokens": 8786
        }))
        .expect("deserialize inclusive");
        let inclusive_flag = AtomicBool::new(false);
        let mapped_inclusive = usage_from_responses(&inclusive, Some(&inclusive_flag));
        assert_eq!(mapped_inclusive.prompt_tokens, Some(8781));
        assert_eq!(mapped_inclusive.total_tokens, Some(8786));
        assert_eq!(mapped_inclusive.cache_read_tokens, Some(8758));
        assert_eq!(mapped_inclusive.cache_write_tokens, Some(20));
        assert!(!inclusive_flag.load(Ordering::Relaxed));

        // Exclusive proxy Turn 1: `input_tokens < cached + written` latches the mode.
        let turn1: ResponsesUsage = serde_json::from_value(serde_json::json!({
            "input_tokens": 50,
            "input_tokens_details": { "cached_tokens": 8000, "cache_write_tokens": 200 },
            "output_tokens": 10,
            "total_tokens": 60
        }))
        .expect("deserialize turn1");
        let mapped1 = usage_from_responses(&turn1, Some(&excludes_cached));
        assert_eq!(mapped1.prompt_tokens, Some(8250));
        assert_eq!(mapped1.total_tokens, Some(8260));
        assert_eq!(mapped1.cache_read_tokens, Some(8000));
        assert_eq!(mapped1.cache_write_tokens, Some(200));
        assert!(excludes_cached.load(Ordering::Relaxed));

        // Exclusive proxy Turn 2: `input_tokens >= cached` still normalizes via sticky flag.
        let turn2: ResponsesUsage = serde_json::from_value(serde_json::json!({
            "input_tokens": 9000,
            "input_tokens_details": { "cached_tokens": 8200 },
            "output_tokens": 10,
            "total_tokens": 9010
        }))
        .expect("deserialize turn2");
        let mapped2 = usage_from_responses(&turn2, Some(&excludes_cached));
        assert_eq!(mapped2.prompt_tokens, Some(17200));
        assert_eq!(mapped2.total_tokens, Some(17210));
        assert_eq!(mapped2.cache_read_tokens, Some(8200));
    }

    #[tokio::test]
    async fn responses_stream_reports_a_network_failure_on_premature_eof() {
        let url = serve_scripted(vec![vec![
            Step::Send(SSE_HEAD.to_string()),
            Step::Send(text_event(ApiKind::Responses, "partial")),
        ]]);
        let client = scripted_client(ApiKind::Responses, url, RetryPolicy::none());
        let stream = client.respond(oneshot("system", "hello"));
        futures_lite::pin!(stream);

        let text = stream.next().await.expect("text event").expect("ok text");
        assert!(matches!(text, Event::Text(ref text) if text == "partial"));

        let error = stream
            .next()
            .await
            .expect("terminal error")
            .expect_err("EOF without a terminal event is a failure");
        assert!(matches!(
            error,
            OpenAIError::Body(zenwave::BodyError::Io(ref source))
                if source.kind() == std::io::ErrorKind::UnexpectedEof
        ));
        assert_eq!(error.failure().kind, aither_core::llm::FailureKind::Network);
        assert!(stream.next().await.is_none());
    }

    #[tokio::test]
    async fn responses_stream_propagates_malformed_sse_json() {
        let url = serve_scripted(vec![vec![
            Step::Send(SSE_HEAD.to_string()),
            Step::Send("data: {truncated-json\n\n".to_string()),
        ]]);
        let client = scripted_client(ApiKind::Responses, url, RetryPolicy::none());
        let stream = client.respond(oneshot("system", "hello"));
        futures_lite::pin!(stream);
        let err = stream
            .next()
            .await
            .expect("stream yields")
            .expect_err("malformed SSE JSON must propagate");
        assert!(matches!(err, OpenAIError::Json(_)), "{err:?}");
    }

    #[tokio::test]
    async fn responses_stream_emits_usage_and_stop_reason_on_incomplete() {
        let incomplete_event = serde_json::json!({
            "type": "response.incomplete",
            "response": {
                "id": "resp_inc_1",
                "incomplete_details": { "reason": "max_output_tokens" },
                "usage": {
                    "input_tokens": 42,
                    "output_tokens": 128,
                    "total_tokens": 170
                }
            }
        });
        let url = serve_scripted(vec![vec![
            Step::Send(SSE_HEAD.to_string()),
            Step::Send(text_event(ApiKind::Responses, "partial")),
            Step::Send(format!("data: {incomplete_event}\n\n")),
        ]]);
        let client = scripted_client(ApiKind::Responses, url, RetryPolicy::none());
        let stream = client.respond(oneshot("system", "hello"));
        futures_lite::pin!(stream);

        let first = stream.next().await.expect("text event").expect("ok text");
        assert!(matches!(first, Event::Text(ref t) if t == "partial"));

        let second = stream.next().await.expect("usage event").expect("ok usage");
        match second {
            Event::Usage(usage) => {
                assert_eq!(usage.prompt_tokens, Some(42));
                assert_eq!(usage.completion_tokens, Some(128));
                assert_eq!(usage.stop_reason.as_deref(), Some("max_output_tokens"));
            }
            other => panic!("expected Usage event, got {other:?}"),
        }
        assert!(stream.next().await.is_none());
    }

    #[tokio::test]
    async fn profile_uses_registry_and_caches_fetched_context_length() {
        // Known model resolves from aither-models without hitting /models.
        let closed_port = std::net::TcpListener::bind("127.0.0.1:0")
            .expect("bind")
            .local_addr()
            .expect("addr")
            .port();
        let known = OpenAI::builder("key")
            .base_url(format!("http://127.0.0.1:{closed_port}"))
            .model("gpt-4o")
            .build();
        let profile = known.profile().await.expect("registry lookup succeeds");
        assert!(profile.context_length > 0);

        // Unknown model fetches /models once and caches across calls.
        let base_url = serve_once(
            r#"{"object":"list","data":[{"id":"custom-proxy-model","context_length":65536}]}"#,
        );
        let custom = OpenAI::builder("key")
            .base_url(base_url)
            .model("custom-proxy-model")
            .build();
        let p1 = custom.profile().await.expect("first profile fetch");
        let p2 = custom.profile().await.expect("second profile uses cache");
        assert_eq!(p1.context_length, 65_536);
        assert_eq!(p2.context_length, 65_536);
    }

    #[test]
    fn debug_redacts_secrets_across_builder_client_and_provider() {
        let builder = OpenAI::builder("sk-live-secret-key")
            .extra_header("X-Custom-Token", "bearer-secret-header");
        let builder_dbg = format!("{builder:?}");
        assert!(!builder_dbg.contains("sk-live-secret-key"));
        assert!(!builder_dbg.contains("bearer-secret-header"));
        assert!(builder_dbg.contains("[REDACTED]"));

        let client = builder.build();
        let client_dbg = format!("{client:?}");
        assert!(!client_dbg.contains("sk-live-secret-key"));
        assert!(!client_dbg.contains("bearer-secret-header"));

        let provider = crate::OpenAIProvider::new("sk-provider-secret");
        let provider_dbg = format!("{provider:?}");
        assert!(!provider_dbg.contains("sk-provider-secret"));
        assert!(provider_dbg.contains("[REDACTED]"));
    }

    #[test]
    fn tool_choice_none_preserves_tool_definitions_for_prefix_cache() {
        let def = aither_core::llm::tool::ToolDefinition::from_parts(
            std::borrow::Cow::Borrowed("terminal"),
            std::borrow::Cow::Borrowed("Run commands"),
            serde_json::json!({"type": "object"}),
        )
        .expect("tool def");
        let kept = filter_tool_definitions(vec![def], &ToolChoice::None);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].name(), "terminal");
        let snapshot = ParameterSnapshot::from(
            &aither_core::llm::model::Parameters::default().tool_choice(ToolChoice::None),
        );
        assert_eq!(
            serde_json::to_value(responses_tool_choice(&snapshot, true)).expect("serialize"),
            serde_json::json!("none")
        );
    }
}

fn filter_tool_definitions(
    defs: Vec<aither_core::llm::tool::ToolDefinition>,
    choice: &ToolChoice,
) -> Vec<aither_core::llm::tool::ToolDefinition> {
    match choice {
        ToolChoice::Exact(name) => defs
            .into_iter()
            .filter(|tool| tool.name() == name)
            .collect(),
        ToolChoice::Auto | ToolChoice::Required | ToolChoice::None => defs,
    }
}

/// Builder for [`OpenAI`] clients.
pub struct Builder {
    api_key: String,
    base_url: String,
    api_kind: ApiKind,
    chat_model: String,
    embedding_model: String,
    embedding_dimensions: usize,
    image_model: String,
    audio_model: String,
    audio_voice: String,
    audio_format: String,
    transcription_model: String,
    moderation_model: String,
    legacy_max_tokens: bool,
    organization: Option<String>,
    native_abilities: Vec<Ability>,
    retry: RetryPolicy,
    idle_timeout: Duration,
    extra_headers: Vec<(String, String)>,
    store: Option<bool>,
}

impl std::fmt::Debug for Builder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let redacted_headers: Vec<(&str, &str)> = self
            .extra_headers
            .iter()
            .map(|(k, _)| (k.as_str(), "[REDACTED]"))
            .collect();
        f.debug_struct("Builder")
            .field("api_key", &"[REDACTED]")
            .field("base_url", &self.base_url)
            .field("api_kind", &self.api_kind)
            .field("chat_model", &self.chat_model)
            .field("embedding_model", &self.embedding_model)
            .field("embedding_dimensions", &self.embedding_dimensions)
            .field("image_model", &self.image_model)
            .field("audio_model", &self.audio_model)
            .field("audio_voice", &self.audio_voice)
            .field("audio_format", &self.audio_format)
            .field("transcription_model", &self.transcription_model)
            .field("moderation_model", &self.moderation_model)
            .field("legacy_max_tokens", &self.legacy_max_tokens)
            .field("organization", &self.organization)
            .field("native_abilities", &self.native_abilities)
            .field("retry", &self.retry)
            .field("idle_timeout", &self.idle_timeout)
            .field("extra_headers", &redacted_headers)
            .field("store", &self.store)
            .finish()
    }
}

impl Builder {
    fn new(api_key: impl Into<String>) -> Self {
        Self {
            api_key: api_key.into(),
            base_url: DEFAULT_BASE_URL.to_string(),
            api_kind: ApiKind::Responses,
            chat_model: DEFAULT_MODEL.to_string(),
            embedding_model: DEFAULT_EMBEDDING_MODEL.to_string(),
            embedding_dimensions: DEFAULT_EMBEDDING_DIM,
            image_model: DEFAULT_IMAGE_MODEL.to_string(),
            audio_model: DEFAULT_AUDIO_MODEL.to_string(),
            audio_voice: DEFAULT_AUDIO_VOICE.to_string(),
            audio_format: DEFAULT_AUDIO_FORMAT.to_string(),
            transcription_model: DEFAULT_TRANSCRIPTION_MODEL.to_string(),
            moderation_model: DEFAULT_MODERATION_MODEL.to_string(),
            legacy_max_tokens: false,
            organization: None,
            native_abilities: Vec::new(),
            retry: RetryPolicy::default(),
            idle_timeout: DEFAULT_IDLE_TIMEOUT,
            extra_headers: Vec::new(),
            store: None,
        }
    }

    /// Set a custom API base URL.
    #[must_use]
    pub fn base_url(mut self, url: impl Into<String>) -> Self {
        self.base_url = url.into();
        self
    }

    /// Use the recommended Responses API.
    #[must_use]
    pub const fn use_responses_api(mut self) -> Self {
        self.api_kind = ApiKind::Responses;
        self
    }

    /// Use the legacy Chat Completions API (deprecated by `OpenAI`).
    #[must_use]
    pub const fn use_chat_completions_api(mut self) -> Self {
        self.api_kind = ApiKind::ChatCompletions;
        self
    }

    /// Send deprecated `max_tokens` alongside `max_completion_tokens` for compatibility.
    ///
    /// `OpenAI` deprecates `max_tokens` and it is incompatible with reasoning models.
    #[must_use]
    pub const fn legacy_max_tokens(mut self, enabled: bool) -> Self {
        self.legacy_max_tokens = enabled;
        self
    }

    /// Select a model identifier (e.g., `gpt-4o-mini`, `o1-mini`).
    #[must_use]
    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.chat_model = sanitize_model(model);
        self
    }

    /// Select the embeddings model identifier.
    #[must_use]
    pub fn embedding_model(mut self, model: impl Into<String>) -> Self {
        let model = sanitize_model(model);
        if let Some(dim) = infer_embedding_dim(&model) {
            self.embedding_dimensions = dim;
        }
        self.embedding_model = model;
        self
    }

    /// Override the embedding vector dimension.
    #[must_use]
    pub const fn embedding_dimensions(mut self, dimensions: usize) -> Self {
        self.embedding_dimensions = dimensions;
        self
    }

    /// Select the image model identifier.
    #[must_use]
    pub fn image_model(mut self, model: impl Into<String>) -> Self {
        self.image_model = sanitize_model(model);
        self
    }

    /// Select the default audio generation model.
    #[must_use]
    pub fn audio_model(mut self, model: impl Into<String>) -> Self {
        self.audio_model = sanitize_model(model);
        self
    }

    /// Override the default TTS voice.
    #[must_use]
    pub fn audio_voice(mut self, voice: impl Into<String>) -> Self {
        self.audio_voice = voice.into();
        self
    }

    /// Override the synthesized audio format.
    #[must_use]
    pub fn audio_format(mut self, format: impl Into<String>) -> Self {
        self.audio_format = format.into();
        self
    }

    /// Select the transcription model identifier.
    #[must_use]
    pub fn transcription_model(mut self, model: impl Into<String>) -> Self {
        self.transcription_model = sanitize_model(model);
        self
    }

    /// Select the moderation model identifier.
    #[must_use]
    pub fn moderation_model(mut self, model: impl Into<String>) -> Self {
        self.moderation_model = sanitize_model(model);
        self
    }

    /// Attach an `OpenAI` organization header.
    #[must_use]
    pub fn organization(mut self, organization: impl Into<String>) -> Self {
        self.organization = Some(organization.into());
        self
    }

    /// Attach an extra header sent with every request.
    ///
    /// Used by endpoints that authenticate or route on custom headers (for
    /// example the `ChatGPT` Codex backend's `ChatGPT-Account-Id`). Headers set
    /// here are sent alongside the built-in `Authorization` header.
    #[must_use]
    pub fn extra_header(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.extra_headers.push((name.into(), value.into()));
        self
    }

    /// Set the Responses API `store` field.
    ///
    /// `store: false` disables server-side response persistence. Some
    /// backends (the `ChatGPT` Codex endpoint) require it to be present and
    /// false; the default `None` omits the field entirely.
    #[must_use]
    pub const fn store(mut self, store: bool) -> Self {
        self.store = Some(store);
        self
    }

    /// Declare extra native capabilities (e.g., web search, PDF understanding) supported by the upstream model.
    #[must_use]
    pub fn native_capabilities(mut self, abilities: impl IntoIterator<Item = Ability>) -> Self {
        for ability in abilities {
            if !self.native_abilities.contains(&ability) {
                self.native_abilities.push(ability);
            }
        }
        self
    }

    /// Mark this model as having built-in web search support.
    #[must_use]
    pub fn enable_native_web_search(self) -> Self {
        self.native_capabilities([Ability::WebSearch])
    }

    /// Mark this model as having native PDF/document understanding.
    #[must_use]
    pub fn enable_native_pdf(self) -> Self {
        self.native_capabilities([Ability::Pdf])
    }

    /// Configure retry behavior for failed requests.
    ///
    /// By default, requests are retried up to 3 times with exponential backoff.
    /// Retries happen on network errors and certain HTTP status codes (429, 500, 502, 503, 504).
    /// The model reports this policy as its [`LanguageModel::retry_policy`],
    /// so an agent retries a response stream that breaks mid-response under it.
    #[must_use]
    pub const fn retry(mut self, policy: RetryPolicy) -> Self {
        self.retry = policy;
        self
    }

    /// Set maximum number of retry attempts.
    #[must_use]
    pub const fn max_retries(mut self, max_retries: u32) -> Self {
        self.retry.max_retries = max_retries;
        self
    }

    /// Disable retries entirely.
    #[must_use]
    pub fn no_retry(mut self) -> Self {
        self.retry = RetryPolicy::none();
        self
    }

    /// Set how long the client waits for the response to start, and then for
    /// each next stream event, before giving up on the attempt.
    ///
    /// Default is [`DEFAULT_IDLE_TIMEOUT`]. A stream that keeps sending is
    /// never cut, however long it runs. Expiry is a transient failure that the
    /// client's retry policy applies to.
    #[must_use]
    pub const fn idle_timeout(mut self, idle_timeout: Duration) -> Self {
        self.idle_timeout = idle_timeout;
        self
    }

    /// Consume the builder and create an [`OpenAI`] client.
    #[must_use]
    pub fn build(self) -> OpenAI {
        OpenAI {
            inner: Arc::new(Config {
                api_key: self.api_key,
                base_url: self.base_url,
                api_kind: self.api_kind,
                #[cfg(feature = "tokenizer")]
                vocabulary: aither_core::tokenizer::Vocabulary::for_model(&self.chat_model),
                chat_model: self.chat_model,
                embedding_model: self.embedding_model,
                embedding_dimensions: self.embedding_dimensions,
                image_model: self.image_model,
                audio_model: self.audio_model,
                audio_voice: self.audio_voice,
                audio_format: self.audio_format,
                transcription_model: self.transcription_model,
                moderation_model: self.moderation_model,
                legacy_max_tokens: self.legacy_max_tokens,
                organization: self.organization,
                native_abilities: self.native_abilities,
                retry: self.retry,
                idle_timeout: self.idle_timeout,
                extra_headers: self.extra_headers,
                store: self.store,
                prompt_excludes_cached: Arc::new(AtomicBool::new(false)),
                cached_context_length: Arc::new(OnceLock::new()),
            }),
        }
    }
}

#[derive(Clone)]
pub struct Config {
    pub(crate) api_key: String,
    pub(crate) base_url: String,
    pub(crate) api_kind: ApiKind,
    pub(crate) chat_model: String,
    pub(crate) embedding_model: String,
    pub(crate) embedding_dimensions: usize,
    pub(crate) image_model: String,
    pub(crate) audio_model: String,
    pub(crate) audio_voice: String,
    pub(crate) audio_format: String,
    pub(crate) transcription_model: String,
    pub(crate) moderation_model: String,
    pub(crate) legacy_max_tokens: bool,
    pub(crate) organization: Option<String>,
    pub(crate) native_abilities: Vec<Ability>,
    pub(crate) retry: RetryPolicy,
    pub(crate) idle_timeout: Duration,
    pub(crate) extra_headers: Vec<(String, String)>,
    pub(crate) store: Option<bool>,
    pub(crate) prompt_excludes_cached: Arc<AtomicBool>,
    pub(crate) cached_context_length: Arc<OnceLock<u32>>,
    /// The published vocabulary `chat_model` counts with, when it has one.
    #[cfg(feature = "tokenizer")]
    pub(crate) vocabulary: Option<aither_core::tokenizer::Vocabulary>,
}

impl std::fmt::Debug for Config {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let redacted_headers: Vec<(&str, &str)> = self
            .extra_headers
            .iter()
            .map(|(k, _)| (k.as_str(), "[REDACTED]"))
            .collect();
        f.debug_struct("Config")
            .field("api_key", &"[REDACTED]")
            .field("base_url", &self.base_url)
            .field("api_kind", &self.api_kind)
            .field("chat_model", &self.chat_model)
            .field("embedding_model", &self.embedding_model)
            .field("embedding_dimensions", &self.embedding_dimensions)
            .field("image_model", &self.image_model)
            .field("audio_model", &self.audio_model)
            .field("audio_voice", &self.audio_voice)
            .field("audio_format", &self.audio_format)
            .field("transcription_model", &self.transcription_model)
            .field("moderation_model", &self.moderation_model)
            .field("legacy_max_tokens", &self.legacy_max_tokens)
            .field("organization", &self.organization)
            .field("native_abilities", &self.native_abilities)
            .field("retry", &self.retry)
            .field("idle_timeout", &self.idle_timeout)
            .field("extra_headers", &redacted_headers)
            .field("store", &self.store)
            .finish_non_exhaustive()
    }
}

impl Config {
    pub(crate) fn request_url(&self, path: &str) -> String {
        format!(
            "{}/{}",
            self.base_url.trim_end_matches('/'),
            path.trim_start_matches('/')
        )
    }

    pub(crate) fn request_auth(&self) -> String {
        format!("Bearer {}", self.api_key)
    }
}

fn sanitize_model(model: impl Into<String>) -> String {
    model.into().trim().to_string()
}

fn infer_embedding_dim(model: &str) -> Option<usize> {
    match model {
        "text-embedding-3-large" => Some(3072),
        "text-embedding-3-small" | "text-embedding-ada-002" => Some(1536),
        _ => None,
    }
}
