//! Asynchronous compaction into a typed handoff document.
//!
//! Compaction used to be a stop-the-world event: the run halted, the model
//! summarized its own transcript, and only then did work resume. That is the
//! worst possible moment to spend a full request, because the window is
//! already near its limit and the user is already waiting.
//!
//! Here it is forked instead. At a request boundary the window is snapshotted
//! together with the sequence number of the next item — the *fork point* —
//! and a handoff request goes out alongside the normal turns. The fork
//! reproduces the main request's prefix byte for byte, so the provider serves
//! it from the same cache the run just paid for. When the handoff lands, the
//! next request boundary applies it: the conversation is replaced by the
//! document, and every item numbered at or above the fork point is kept
//! verbatim because the document cannot possibly describe it.
//!
//! The result is a *typed* document rather than prose, and the type is the
//! embedder's: a [`HandoffSchema`] gives the schema the model fills, the
//! instruction that asks for it, and the text it renders back into the
//! conversation. aither reads from it only what restoration needs, the
//! [`Restoration`]. [`HandoffDocument`] is the schema aither ships.
//!
//! Structured output is tried first; a model whose response does not parse
//! or validate gets up to two corrective retries quoting its own failure
//! (first preserving structured output, then falling back to raw JSON text),
//! and then the compaction is reported as failed instead of silently storing
//! something unusable.

use std::future::Future;
use std::marker::PhantomData;
use std::pin::Pin;

use aither_core::llm::{Classify, Event, Failure, LLMRequest, Message, Role};
use aither_core::{LanguageModel, llm::GenerateError};
use askama::Template;
use futures_lite::StreamExt as _;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sync_wrapper::SyncWrapper;

/// A handoff document type a compaction asks the model to fill.
///
/// The type's JSON schema is the structured output the compaction requests,
/// so its fields are what the model writes. The rest is what the embedder
/// decides about its handoff: the instruction that asks for it, the
/// corrective prompt after an unusable answer, what makes a document
/// unusable, and the text the conversation reads in place of everything the
/// handoff replaced.
///
/// aither needs only the [`Restoration`] from it — the file ranges and
/// skills to put back in view — and builds the index of on-disk materials
/// itself, passing it to [`render`](Self::render).
pub trait HandoffSchema: JsonSchema + DeserializeOwned + Send + 'static {
    /// The instruction appended to the conversation to ask for this
    /// document.
    fn instruction(prompt: &HandoffPrompt<'_>) -> String;

    /// The corrective prompt sent once after a response that did not parse
    /// or validate; `reason` says what was wrong with it.
    fn retry(reason: &str) -> String;

    /// Checks a parsed document before it is accepted.
    ///
    /// # Errors
    ///
    /// Returns [`InvalidHandoff`] when the document is unusable; its reason
    /// is quoted to the model in the retry.
    fn validate(&self) -> Result<(), InvalidHandoff> {
        Ok(())
    }

    /// Renders the document as the text the conversation reads from now on.
    ///
    /// `file_index` is the mechanical index of on-disk materials the
    /// compacted conversation produced (`path — description` entries); the
    /// model does not write it, because a missing entry means redone work.
    fn render(&self, file_index: &[String]) -> String;

    /// Takes out what restoration puts back in view.
    fn into_restoration(self) -> Restoration;
}

/// What the instruction of a compaction is rendered from.
#[derive(Debug, Clone, Copy)]
pub struct HandoffPrompt<'a> {
    /// What the handoff should focus on, when a caller said; trimmed and
    /// never empty.
    pub focus: Option<&'a str>,
    /// The session's skills the handoff may name for restoration.
    pub skills: &'a [SkillCatalogEntry],
    /// The attachments of the user messages below the fork the handoff may
    /// name to keep.
    pub attachments: &'a [AttachmentCatalogEntry],
}

/// What a handoff asks to be put back in view after compaction.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Restoration {
    /// File ranges restored verbatim, in order.
    pub context_files: Vec<ContextFile>,
    /// Names of catalog skills whose instructions are restored; a name not
    /// in the catalog is reported instead.
    pub skills: Vec<String>,
    /// Ids of catalog attachments kept in their user messages; an id not
    /// in the catalog is reported instead.
    pub attachments: Vec<String>,
}

/// Why a parsed handoff document is unusable.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{reason}")]
pub struct InvalidHandoff {
    /// What is wrong with the document, as the retry quotes it.
    pub reason: String,
}

impl InvalidHandoff {
    /// An invalid handoff for `reason`.
    pub fn new(reason: impl Into<String>) -> Self {
        Self {
            reason: reason.into(),
        }
    }
}

impl From<InvalidHandoff> for CompactionError {
    fn from(error: InvalidHandoff) -> Self {
        Self::Invalid {
            reason: error.reason,
        }
    }
}

/// The handoff schema aither ships: the task, decisions, errors, pending
/// work and recovery hints, plus the files and skills to restore.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct HandoffDocument {
    /// What the user asked for, and how far it has got.
    pub current_task: String,
    /// Decisions, constraints and patterns that must survive.
    pub key_decisions: Vec<String>,
    /// File ranges the next turns need in view, restored verbatim on apply.
    #[serde(default)]
    pub context_files: Vec<ContextFile>,
    /// Errors encountered and how they were resolved.
    pub errors_fixes: Vec<String>,
    /// Remaining work, in order, starting with the next action.
    pub pending_work: Vec<String>,
    /// Where the rest of the state can be recovered from.
    pub recovery_hints: Vec<String>,
    /// Session skills whose instructions the next turns need in view,
    /// chosen from the catalog the instruction lists.
    #[serde(default)]
    pub skills: Vec<String>,
    /// Attachments of user messages the next turns must see again, by
    /// their id in the catalog the instruction lists; every other
    /// attachment below the fork is stripped on apply.
    #[serde(default)]
    pub attachments: Vec<KeptAttachment>,
}

/// A file range the next turns need in view, named by the handoff.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ContextFile {
    /// Path to the file, as it appears on disk.
    pub path: String,
    /// The 1-based inclusive line range to restore; absent restores the
    /// whole file.
    pub lines: Option<LineRange>,
    /// Why the next turns need this file in view.
    pub why: String,
}

/// An attachment the next turns must see again, named by the id the
/// instruction's catalog gave it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct KeptAttachment {
    /// The attachment's id in the catalog the instruction listed.
    pub id: String,
    /// What in it the remaining work must match or inspect.
    pub why: String,
}

/// A 1-based inclusive line range inside a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
pub struct LineRange {
    /// First line to restore.
    pub start: u32,
    /// Last line to restore.
    pub end: u32,
}

/// A skill the handoff may name for restoration.
///
/// The session's skill catalog is offered to the summarising model so it can
/// name skills by their registry name; on apply, only names found in the
/// catalog are restored, and the rest are reported.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillCatalogEntry {
    /// The name the handoff names.
    pub name: String,
    /// What the skill is for, shown in the compaction prompt.
    pub description: String,
    /// The text restored into `<restored_context>`.
    pub instructions: String,
}

/// A catalog attachment's place in the window.
///
/// Synthetic sequence number identifying attachments already carried on the
/// active [`Handoff`] when building a subsequent compaction's catalog.
pub const HANDOFF_ATTACHMENT_SEQ: u64 = u64::MAX;

/// The sequence number identifies the user message carrying it; the index
/// its position in that message's attachments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AttachmentRef {
    /// Sequence number of the user message carrying the attachment, or
    /// [`HANDOFF_ATTACHMENT_SEQ`] when carried on the active [`Handoff`].
    pub seq: u64,
    /// Index of the attachment within that message.
    pub index: usize,
}

/// An attachment of a user message below the fork, offered to the
/// compaction model so the handoff can name it to be kept.
///
/// The catalog is built when the fork is taken and the instruction renders
/// exactly it, so on apply a named id resolves against what the model saw
/// and the attachment stays in the message it came with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttachmentCatalogEntry {
    /// The id the handoff names, `attachment-N` in conversation order.
    pub id: String,
    /// The attachment's media type.
    pub media_type: String,
    /// The beginning of the user message the attachment came with, empty
    /// when the message has no text.
    pub excerpt: String,
    /// Where the attachment sits in the window.
    pub reference: AttachmentRef,
}

#[derive(Template)]
#[template(path = "handoff_document.md", escape = "none")]
struct HandoffDocumentTemplate<'a> {
    handoff: &'a HandoffDocument,
    file_index: &'a [String],
}

#[derive(Template)]
#[template(path = "compaction_instruction.txt", escape = "none")]
struct CompactionInstruction<'a> {
    focus: Option<&'a str>,
    skills: &'a [SkillCatalogEntry],
    attachments: &'a [AttachmentCatalogEntry],
}

#[derive(Template)]
#[template(path = "compaction_retry.txt", escape = "none")]
struct CompactionRetry<'a> {
    reason: &'a str,
}

impl HandoffSchema for HandoffDocument {
    /// Asks for every field, offering the skill catalog by name.
    ///
    /// # Panics
    ///
    /// Panics if the bundled instruction template cannot be rendered, which
    /// is a build-time error in the template rather than a runtime condition.
    fn instruction(prompt: &HandoffPrompt<'_>) -> String {
        CompactionInstruction {
            focus: prompt.focus,
            skills: prompt.skills,
            attachments: prompt.attachments,
        }
        .render()
        .expect("compaction instruction template must render")
    }

    /// Quotes `reason` and restates the keys.
    ///
    /// # Panics
    ///
    /// Panics if the bundled retry template cannot be rendered.
    fn retry(reason: &str) -> String {
        CompactionRetry { reason }
            .render()
            .expect("compaction retry template must render")
    }

    /// Rejects an empty `current_task`: a handoff without it tells the next
    /// instance nothing about what it is supposed to be doing, and is worse
    /// than no handoff at all.
    fn validate(&self) -> Result<(), InvalidHandoff> {
        if self.current_task.trim().is_empty() {
            return Err(InvalidHandoff::new("current_task must not be empty"));
        }
        Ok(())
    }

    /// Renders the document as Markdown, one section per field.
    ///
    /// # Panics
    ///
    /// Panics if the bundled handoff template cannot be rendered.
    fn render(&self, file_index: &[String]) -> String {
        HandoffDocumentTemplate {
            handoff: self,
            file_index,
        }
        .render()
        .expect("handoff document template must render")
    }

    fn into_restoration(self) -> Restoration {
        Restoration {
            context_files: self.context_files,
            skills: self.skills,
            attachments: self.attachments.into_iter().map(|kept| kept.id).collect(),
        }
    }
}

/// Why a compaction could not produce a usable handoff document.
#[derive(Debug, Clone, thiserror::Error)]
pub enum CompactionError {
    /// The provider failed before producing a response.
    #[error("compaction request failed: {message}")]
    Provider {
        /// The provider's error message.
        message: String,
        /// How the provider error classifies.
        failure: Failure,
    },

    /// The model answered, but not with a usable handoff document.
    #[error("compaction produced an invalid handoff document: {reason}")]
    Invalid {
        /// What was wrong with the document.
        reason: String,
    },

    /// There was nothing to compact.
    #[error("compaction found no conversation to summarize")]
    Empty,
}

/// Joins an index entry's path to its description.
const INDEX_SEPARATOR: &str = " — ";

/// The handoff a [`Context`](crate::context::Context) carries between compactions.
///
/// Holds the text the conversation reads in place of what it replaced, folded
/// user messages and in-flight post-fork activity, and the file index the next
/// compaction extends.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Handoff {
    /// The rendered handoff summary, as produced by the compaction schema.
    text: String,
    /// The mechanical index of on-disk materials, carried into the next
    /// compaction so a file indexed once stays indexed.
    file_index: Vec<String>,
    /// Verbatim user messages from before the fork, kept in chronological
    /// order inside `<handoff>` up to `user_message_budget`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    user_messages: Vec<String>,
    /// User messages that arrived at or after the fork during compaction,
    /// rendered in-place in `post_fork` on this handoff and carried into the
    /// next compaction's `user_messages` pool.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    post_fork_user_messages: Vec<String>,
    /// Chronological transcript of conversation activity (`>= fork_point`)
    /// that ran while this handoff was being generated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    post_fork: Option<String>,
    /// Whether this handoff was committed by [`Context::apply_handoff`](crate::context::Context::apply_handoff),
    /// in which case it emits a post-compaction resume notice.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    applied: bool,
    /// Rendered `<restored_context>` body to accompany the resume notice.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    restored_context: Option<String>,
    /// Attachments retained across compaction (named pre-fork attachments
    /// plus attachments on folded post-fork messages).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    attachments: Vec<aither_core::llm::Attachment>,
}

#[derive(Template)]
#[template(path = "handoff_folded.md", escape = "none")]
struct HandoffFoldedTemplate<'a> {
    summary: &'a str,
    user_messages: &'a [String],
    post_fork: Option<&'a str>,
}

#[derive(Template)]
#[template(path = "compaction_resume.md", escape = "none")]
struct CompactionResumeTemplate<'a> {
    had_post_fork: bool,
    restored_context: Option<&'a str>,
}

impl Handoff {
    /// A handoff of plain `text`, with no file index.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            file_index: Vec::new(),
            user_messages: Vec::new(),
            post_fork_user_messages: Vec::new(),
            post_fork: None,
            applied: false,
            restored_context: None,
            attachments: Vec::new(),
        }
    }

    /// A handoff of `text` that carries `file_index`.
    #[must_use]
    pub const fn with_file_index(text: String, file_index: Vec<String>) -> Self {
        Self {
            text,
            file_index,
            user_messages: Vec::new(),
            post_fork_user_messages: Vec::new(),
            post_fork: None,
            applied: false,
            restored_context: None,
            attachments: Vec::new(),
        }
    }

    /// The handoff summary text, before folded user messages and post-fork
    /// activity are appended.
    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    /// The full body rendered inside `<handoff>`, including folded verbatim
    /// user messages and post-fork activity when present.
    ///
    /// # Panics
    ///
    /// Panics if the bundled folded handoff template cannot be rendered.
    #[must_use]
    pub fn body(&self) -> String {
        if self.user_messages.is_empty() && self.post_fork.is_none() {
            return self.text.clone();
        }
        HandoffFoldedTemplate {
            summary: &self.text,
            user_messages: &self.user_messages,
            post_fork: self.post_fork.as_deref(),
        }
        .render()
        .expect("handoff folded template must render")
    }

    /// Renders the post-compaction resume notice (and `<restored_context>`,
    /// when present) for an applied handoff.
    ///
    /// # Panics
    ///
    /// Panics if the bundled compaction resume template cannot be rendered.
    #[must_use]
    pub fn render_resume(&self) -> Option<String> {
        if !self.applied && self.restored_context.is_none() {
            return None;
        }
        Some(
            CompactionResumeTemplate {
                had_post_fork: self.post_fork.is_some(),
                restored_context: self.restored_context.as_deref(),
            }
            .render()
            .expect("compaction resume template must render"),
        )
    }

    /// The file index entries this handoff carries.
    #[must_use]
    pub fn file_index(&self) -> &[String] {
        &self.file_index
    }

    /// Verbatim user messages folded into this handoff from before the fork.
    #[must_use]
    pub fn user_messages(&self) -> &[String] {
        &self.user_messages
    }

    /// Chronological transcript of post-fork activity folded into this handoff.
    #[must_use]
    pub fn post_fork(&self) -> Option<&str> {
        self.post_fork.as_deref()
    }

    /// Attachments retained across the compaction on the opening user turn.
    #[must_use]
    pub fn attachments(&self) -> &[aither_core::llm::Attachment] {
        &self.attachments
    }

    pub(crate) fn set_file_index(&mut self, file_index: Vec<String>) {
        self.file_index = file_index;
    }

    pub(crate) fn set_restored_context(&mut self, restored_context: Option<String>) {
        self.restored_context = restored_context;
    }

    pub(crate) fn carried_user_messages(&self) -> impl Iterator<Item = &str> {
        self.user_messages
            .iter()
            .chain(self.post_fork_user_messages.iter())
            .map(String::as_str)
    }

    pub(crate) fn apply_folded(
        &mut self,
        user_messages: Vec<String>,
        post_fork_user_messages: Vec<String>,
        post_fork: Option<String>,
        attachments: Vec<aither_core::llm::Attachment>,
    ) {
        self.applied = true;
        self.user_messages = user_messages;
        self.post_fork_user_messages = post_fork_user_messages;
        self.post_fork = post_fork;
        self.attachments = attachments;
    }
}

/// Finds the files a tool result names, for the handoff's file index.
///
/// What counts as a file the model may want restored after a compaction is
/// the embedder's decision: aither knows nothing of the paths its tools
/// print. An agent built without one indexes nothing.
pub trait FileReferences: Send + Sync + 'static {
    /// The files `output`, one tool result, names: paths or URLs the
    /// restoration can read back.
    fn files(&self, output: &str) -> Vec<String>;
}

/// A shared [`FileReferences`], carried by the agent and its compactions.
#[derive(Clone)]
pub struct AnyFileReferences(std::sync::Arc<dyn FileReferences>);

impl AnyFileReferences {
    /// Shares `references`.
    #[must_use]
    pub fn new(references: impl FileReferences) -> Self {
        Self(std::sync::Arc::new(references))
    }
}

impl std::fmt::Debug for AnyFileReferences {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("AnyFileReferences").finish()
    }
}

/// Builds the mechanical file index for a handoff from conversation messages.
///
/// Asks `references` for the files each tool result names and pairs each with
/// the description of the tool call that produced it. `previous` is the file
/// index of the handoff being replaced: its entries are kept, so a file
/// indexed by an earlier compaction stays indexed. Later mentions of the same
/// path win.
#[must_use]
pub fn build_file_index(
    previous: &[String],
    messages: &[Message],
    references: Option<&AnyFileReferences>,
) -> Vec<String> {
    use std::collections::HashMap;

    let mut call_description: HashMap<&str, &str> = HashMap::new();
    for message in messages {
        for call in message.tool_calls() {
            if let Some(description) = call.arguments.get("description").and_then(|v| v.as_str()) {
                call_description.insert(call.id.as_str(), description);
            }
        }
    }

    let mut index: indexmap::IndexMap<String, Option<String>> = indexmap::IndexMap::new();
    for entry in previous {
        match entry.split_once(INDEX_SEPARATOR) {
            Some((path, description)) => {
                index.insert(path.to_string(), Some(description.to_string()));
            }
            None => {
                index.insert(entry.clone(), None);
            }
        }
    }
    for message in messages {
        let Message::Tool {
            content,
            tool_call_id,
            ..
        } = message
        else {
            continue;
        };
        let description = call_description
            .get(tool_call_id.as_str())
            .map(|description| (*description).to_string());
        for file in references.iter().flat_map(|found| found.0.files(content)) {
            index.insert(file, description.clone());
        }
    }

    index
        .into_iter()
        .map(|(path, description)| match description {
            Some(description) => format!("{path}{INDEX_SEPARATOR}{description}"),
            None => path,
        })
        .collect()
}

/// A compaction snapshot taken at a request boundary, asking for a `D`.
pub struct CompactionFork<D> {
    /// Sequence number of the first item the handoff will *not* describe.
    fork_point: u64,
    /// The file index of the handoff this compaction replaces.
    previous_file_index: Vec<String>,
    /// Finds the files the conversation's tool results name, for the file
    /// index.
    references: Option<AnyFileReferences>,
    /// The attachment catalog the instruction renders, carried to the
    /// completed compaction so apply resolves the handoff's names against
    /// exactly what the model saw.
    attachment_catalog: Vec<AttachmentCatalogEntry>,
    /// The main request, source blocks, tools and cache parameters included,
    /// with the handoff instruction appended to its messages. Replaying it is
    /// what lets the provider serve the compaction from the same prefix
    /// cache the run just paid for.
    request: LLMRequest,
    /// The schema the model fills; no `D` is held.
    schema: PhantomData<fn() -> D>,
}

impl<D> std::fmt::Debug for CompactionFork<D> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CompactionFork")
            .field("fork_point", &self.fork_point)
            .field("schema", &std::any::type_name::<D>())
            .finish_non_exhaustive()
    }
}

/// Attempts structured handoff generation and validates the parsed document.
///
/// Returns `Ok(Ok(document))` when valid, `Ok(Err((reason, bad_response)))`
/// when the model replied with an unparseable or invalid document, or
/// `Err(CompactionError::Provider { .. })` on provider failure.
async fn try_structured_handoff<D: HandoffSchema, M: LanguageModel>(
    model: &M,
    request: LLMRequest,
) -> Result<Result<D, (String, Option<String>)>, CompactionError> {
    match model.generate::<D>(request).await {
        Ok(document) => match document.validate() {
            Ok(()) => Ok(Ok(document)),
            Err(error) => Ok(Err((error.reason, None))),
        },
        Err(GenerateError::Provider(error)) => Err(CompactionError::Provider {
            message: error.to_string(),
            failure: error.failure(),
        }),
        Err(GenerateError::Parse { source, response }) => {
            let reason = GenerateError::<M::Error>::Parse {
                source,
                response: response.clone(),
            }
            .to_string();
            let trimmed = response.trim();
            let bad = (!trimmed.is_empty()).then(|| trimmed.to_string());
            Ok(Err((reason, bad)))
        }
    }
}

impl<D: HandoffSchema> CompactionFork<D> {
    /// Forks `request` — the exact request the run is about to send — into a
    /// compaction request for a `D`, optionally focused by `focus`.
    /// `previous_file_index` is the file index of the handoff the result
    /// will replace, and `attachments` the catalog of attachments the user
    /// messages below `fork_point` carry, which the instruction offers for
    /// the handoff to name.
    ///
    /// The instruction [`D::instruction`](HandoffSchema::instruction)
    /// renders is *appended* and the tool definitions and parameters are
    /// reused untouched: everything up to the instruction is byte-for-byte
    /// what the main request sent, so the provider's prefix cache still
    /// applies.
    ///
    /// # Errors
    ///
    /// Returns [`CompactionError::Empty`] when the request carries no
    /// conversation to summarize.
    pub fn new(
        request: &LLMRequest,
        fork_point: u64,
        previous_file_index: &[String],
        focus: Option<&str>,
        skills: &[SkillCatalogEntry],
        attachments: &[AttachmentCatalogEntry],
    ) -> Result<Self, CompactionError> {
        if request
            .messages()
            .iter()
            .all(|message| matches!(message.role(), Role::System | Role::Configuration))
        {
            return Err(CompactionError::Empty);
        }
        let focus = focus.map(str::trim).filter(|focus| !focus.is_empty());
        let instruction = D::instruction(&HandoffPrompt {
            focus,
            skills,
            attachments,
        });
        let mut messages = request.messages().to_vec();
        let leading_system = messages
            .iter()
            .take_while(|message| message.role() == Role::System)
            .count();
        // Strip any trailing mid-conversation `Role::System` message (the
        // volatile live tail) so the appended user instruction never follows a
        // mid-conversation system turn (`system -> user` is rejected by Claude)
        // and the fork replays only the cached prefix.
        while messages.len() > leading_system {
            if let Some(pos) = messages[leading_system..]
                .iter()
                .rposition(|message| message.role() != Role::Configuration)
            {
                let index = leading_system + pos;
                if messages[index].role() == Role::System {
                    messages.remove(index);
                    continue;
                }
            }
            break;
        }
        messages.push(Message::user(instruction));
        Ok(Self {
            fork_point,
            previous_file_index: previous_file_index.to_vec(),
            references: None,
            attachment_catalog: attachments.to_vec(),
            request: LLMRequest::new(messages)
                .with_parameters(request.parameters().clone())
                .with_tool_definitions(request.tool_definitions().to_vec()),
            schema: PhantomData,
        })
    }

    /// Sets how the file index finds the files the conversation's tool
    /// results name.
    #[must_use]
    pub fn with_file_references(mut self, references: Option<AnyFileReferences>) -> Self {
        self.references = references;
        self
    }

    /// The sequence number items must reach to survive this compaction.
    #[must_use]
    pub const fn fork_point(&self) -> u64 {
        self.fork_point
    }

    /// The request the fork replays, instruction included.
    #[must_use]
    pub const fn request(&self) -> &LLMRequest {
        &self.request
    }

    /// Runs the compaction against `model`.
    ///
    /// Structured output is attempted first. A schema mismatch or a document
    /// [`D::validate`](HandoffSchema::validate) rejects earns up to two
    /// corrective retries, [`D::retry`](HandoffSchema::retry), quoting the
    /// failure back to the model: the first retry keeps structured output
    /// enabled so schema-capable providers still enforce the JSON schema, and
    /// the final retry falls back to plain text parsing for providers whose
    /// structured output mode misbehaves. The accepted document is rendered
    /// with the file index and split into the handoff and its restoration.
    ///
    /// # Errors
    ///
    /// Returns [`CompactionError`] when the provider fails, or when every
    /// corrective retry also fails to produce a valid document.
    pub async fn run<M: LanguageModel>(
        self,
        model: M,
    ) -> Result<CompletedCompaction, CompactionError> {
        let Self {
            fork_point,
            request,
            previous_file_index,
            references,
            attachment_catalog,
            ..
        } = self;
        let file_index = build_file_index(
            &previous_file_index,
            request.messages(),
            references.as_ref(),
        );
        let (mut reason, mut bad_response) =
            match try_structured_handoff::<D, M>(&model, request.clone()).await? {
                Ok(document) => {
                    return Ok(CompletedCompaction::new(
                        fork_point,
                        document,
                        file_index,
                        attachment_catalog,
                    ));
                }
                Err(invalid) => invalid,
            };

        let (mut messages, parameters, definitions) = request.into_parts();
        if let Some(previous) = bad_response.take() {
            messages.push(Message::assistant(previous));
        }
        messages.push(Message::user(D::retry(&reason)));

        // Retry 1: keep structured output enabled so schema-capable models can
        // correct a field type or validation error without losing schema enforcement.
        tracing::warn!(attempt = 1, reason = %reason, "retrying compaction with structured output");
        let structured_retry = LLMRequest::new(messages.clone())
            .with_parameters(parameters.clone())
            .with_tool_definitions(definitions.clone());
        match try_structured_handoff::<D, M>(&model, structured_retry).await? {
            Ok(document) => {
                return Ok(CompletedCompaction::new(
                    fork_point,
                    document,
                    file_index,
                    attachment_catalog,
                ));
            }
            Err((next_reason, next_bad)) => {
                reason = next_reason;
                bad_response = next_bad;
            }
        }

        // Retry 2: fall back to plain completion parsing for models whose
        // structured-output mode fails to conform.
        tracing::warn!(attempt = 2, reason = %reason, "retrying compaction with raw JSON fallback");
        if let Some(previous) = bad_response.take() {
            messages.push(Message::assistant(previous));
        }
        messages.push(Message::user(D::retry(&reason)));
        let fallback_request = LLMRequest::new(messages)
            .with_parameters(parameters)
            .with_tool_definitions(definitions);
        let response = collect_text(&model, fallback_request).await?;
        let document = parse_handoff::<D>(&response)?;
        document.validate()?;
        Ok(CompletedCompaction::new(
            fork_point,
            document,
            file_index,
            attachment_catalog,
        ))
    }
}

impl CompletedCompaction {
    /// Splits an accepted `document` into the handoff it renders to, with
    /// `file_index`, and its restoration; `attachment_catalog` is the
    /// catalog the instruction offered the document's attachments against.
    pub(crate) fn new<D: HandoffSchema>(
        fork_point: u64,
        document: D,
        file_index: Vec<String>,
        attachment_catalog: Vec<AttachmentCatalogEntry>,
    ) -> Self {
        let text = document.render(&file_index);
        Self {
            fork_point,
            handoff: Handoff::with_file_index(text, file_index),
            restoration: document.into_restoration(),
            attachment_catalog,
        }
    }
}

/// A compaction that has landed but not yet been folded into the window.
///
/// The handoff is applied at the next request boundary rather than the moment
/// it arrives: mid-turn the conversation holds tool calls whose results have
/// not been appended yet, and replacing it there would strand them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompletedCompaction {
    /// Sequence number items must reach to survive the handoff.
    pub fork_point: u64,
    /// The handoff that replaces everything older than the fork point.
    pub handoff: Handoff,
    /// What the handoff asked to put back in view.
    pub restoration: Restoration,
    /// The attachment catalog the instruction offered, so the ids the
    /// handoff named resolve against what the model saw.
    pub attachment_catalog: Vec<AttachmentCatalogEntry>,
}

/// The owned, `'static` future a forked compaction runs as.
type CompactionFuture =
    Pin<Box<dyn Future<Output = Result<CompletedCompaction, CompactionError>> + Send>>;

/// A compaction that is in flight while the run continues.
///
/// The future is owned and `'static`, which is what lets it be carried across
/// turn boundaries and polled next to the model stream without an executor:
/// the agent races the two with [`futures_lite::future::or`] and keeps
/// whichever finishes.
pub struct PendingCompaction {
    fork_point: u64,
    /// The compaction in flight.
    ///
    /// A future built from provider futures is `Send` but says nothing about
    /// `Sync`, and the agent that owns this has to stay `Sync` to live inside
    /// a tool. [`SyncWrapper`] grants exactly that: `Sync` in exchange for
    /// `&mut`-only access, which is all polling ever needs.
    future: SyncWrapper<CompactionFuture>,
}

impl std::fmt::Debug for PendingCompaction {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PendingCompaction")
            .field("fork_point", &self.fork_point)
            .finish_non_exhaustive()
    }
}

impl PendingCompaction {
    /// Starts `fork` against an owned `model`.
    #[must_use]
    pub fn start<D: HandoffSchema, M: LanguageModel + 'static>(
        fork: CompactionFork<D>,
        model: M,
    ) -> Self {
        let fork_point = fork.fork_point();
        Self {
            fork_point,
            future: SyncWrapper::new(Box::pin(fork.run(model))),
        }
    }

    /// The sequence number items must reach to survive this compaction.
    #[must_use]
    pub const fn fork_point(&self) -> u64 {
        self.fork_point
    }

    /// Awaits the completed compaction.
    pub fn wait(
        &mut self,
    ) -> impl Future<Output = Result<CompletedCompaction, CompactionError>> + '_ {
        self.future.get_mut()
    }
}

/// Parses a handoff document from a raw model response.
///
/// Models wrap JSON in prose and code fences no matter what the prompt says,
/// so the outermost braces are located rather than trusting the whole body.
fn parse_handoff<D: DeserializeOwned>(response: &str) -> Result<D, CompactionError> {
    let trimmed = response.trim();
    if trimmed.is_empty() {
        return Err(CompactionError::Invalid {
            reason: "the model returned an empty response".to_string(),
        });
    }
    let json = match (trimmed.find('{'), trimmed.rfind('}')) {
        (Some(start), Some(end)) if end > start => &trimmed[start..=end],
        _ => trimmed,
    };
    serde_json::from_str(json).map_err(|error| CompactionError::Invalid {
        reason: error.to_string(),
    })
}

/// Collects the text of a non-streaming completion.
async fn collect_text<M: LanguageModel>(
    model: &M,
    request: LLMRequest,
) -> Result<String, CompactionError> {
    let stream = model.respond(request);
    futures_lite::pin!(stream);
    let mut text = String::new();
    while let Some(event) = stream.next().await {
        match event {
            Ok(Event::Text(chunk)) => text.push_str(&chunk),
            Ok(_) => {}
            Err(error) => {
                return Err(CompactionError::Provider {
                    message: error.to_string(),
                    failure: error.failure(),
                });
            }
        }
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aither_core::llm::ToolCall;

    /// Names every word that is a path under `outputs/` or `artifacts/`.
    struct UnderDirectories;

    impl FileReferences for UnderDirectories {
        fn files(&self, output: &str) -> Vec<String> {
            output
                .split_whitespace()
                .filter(|word| word.starts_with("outputs/") || word.starts_with("artifacts/"))
                .map(str::to_string)
                .collect()
        }
    }

    fn references() -> AnyFileReferences {
        AnyFileReferences::new(UnderDirectories)
    }

    #[test]
    fn build_file_index_pairs_outputs_with_call_descriptions() {
        let messages = vec![
            Message::assistant_with_tool_calls(
                "",
                vec![ToolCall::new(
                    "call_1",
                    "terminal",
                    serde_json::json!({
                        "description": "Fetch WebGPU status pages",
                        "script": "webfetch https://caniuse.com"
                    }),
                )],
            ),
            Message::tool(
                "call_1",
                "Output saved to outputs/river.txt (100 lines, 5000 bytes)",
            ),
            Message::assistant_with_tool_calls(
                "",
                vec![ToolCall::new(
                    "call_2",
                    "terminal",
                    serde_json::json!({"description": "Write deck", "script": "tee artifacts/slides.md"}),
                )],
            ),
            Message::tool("call_2", "wrote artifacts/slides.md"),
        ];

        let index = build_file_index(&[], &messages, Some(&references()));
        assert_eq!(index.len(), 2);
        assert!(
            index[0].contains("outputs/river.txt")
                && index[0].contains("Fetch WebGPU status pages"),
            "index entry should pair path with description: {index:?}"
        );
        assert!(index[1].contains("artifacts/slides.md") && index[1].contains("Write deck"));
    }

    #[test]
    fn build_file_index_keeps_latest_description_per_path() {
        let messages = vec![
            Message::assistant_with_tool_calls(
                "",
                vec![ToolCall::new(
                    "call_1",
                    "terminal",
                    serde_json::json!({"description": "first pass"}),
                )],
            ),
            Message::tool("call_1", "see artifacts/report.md"),
            Message::assistant_with_tool_calls(
                "",
                vec![ToolCall::new(
                    "call_2",
                    "terminal",
                    serde_json::json!({"description": "final revision"}),
                )],
            ),
            Message::tool("call_2", "updated artifacts/report.md"),
        ];

        let index = build_file_index(&[], &messages, Some(&references()));
        assert_eq!(index.len(), 1);
        assert!(index[0].contains("final revision"));
    }

    fn read_file_messages(id: &str, description: &str, path: &str) -> Vec<Message> {
        vec![
            Message::assistant_with_tool_calls(
                "",
                vec![ToolCall::new(
                    id,
                    "terminal",
                    serde_json::json!({"description": description}),
                )],
            ),
            Message::tool(id, format!("saved {path}")),
        ]
    }

    /// Compacts `context` the way a run does: indexes the conversation seeded
    /// with the current handoff's index, then folds the result into the window.
    fn compact(context: &mut crate::context::Context) -> Vec<String> {
        let file_index = build_file_index(
            context.handoff_file_index(),
            &context.build_request(&[]),
            Some(&references()),
        );
        context.apply_handoff(
            Handoff::with_file_index("task".to_string(), file_index.clone()),
            u64::MAX,
            0,
            &std::collections::HashSet::new(),
        );
        file_index
    }

    #[test]
    fn the_second_handoff_keeps_files_indexed_by_the_first() {
        let mut context = crate::context::Context::new();
        for message in read_file_messages("call_1", "Fetch notes", "artifacts/notes.md") {
            context.push(message);
        }
        let first = compact(&mut context);
        assert_eq!(first, ["artifacts/notes.md — Fetch notes"]);

        for message in read_file_messages("call_2", "Write deck", "artifacts/slides.md") {
            context.push(message);
        }
        let second = compact(&mut context);
        assert_eq!(
            second,
            [
                "artifacts/notes.md — Fetch notes",
                "artifacts/slides.md — Write deck"
            ]
        );

        for message in read_file_messages("call_3", "Revised notes", "artifacts/notes.md") {
            context.push(message);
        }
        let third = compact(&mut context);
        assert_eq!(
            third,
            [
                "artifacts/notes.md — Revised notes",
                "artifacts/slides.md — Write deck"
            ]
        );
    }

    #[test]
    fn handoff_markdown_renders_file_index_section() {
        let handoff = HandoffDocument {
            current_task: "task".to_string(),
            ..HandoffDocument::default()
        };
        let markdown = handoff.render(&["outputs/a-b-c-d.txt — research notes".to_string()]);
        assert!(markdown.contains("Materials Already On Disk"));
        assert!(markdown.contains("outputs/a-b-c-d.txt — research notes"));
        assert!(markdown.contains("Read the file instead of redoing the work"));
    }

    #[test]
    fn a_handoff_without_a_current_task_is_rejected() {
        let error = HandoffDocument::default()
            .validate()
            .expect_err("empty current_task must not validate");
        assert!(error.reason.contains("current_task"));
    }

    /// A PNG screenshot the way a host attaches one to a user message.
    fn screenshot(name: &str) -> aither_core::llm::Attachment {
        aither_core::llm::Attachment::new(
            format!("https://files.example.com/{name}.png")
                .parse()
                .expect("url"),
            "image/png".parse().expect("media type"),
        )
    }

    /// The instruction offers the catalog the window built: each entry's
    /// id, media type and the excerpt of its message, cut to a character
    /// boundary on Chinese, Japanese and Korean text.
    #[test]
    fn the_instruction_renders_the_attachment_catalog() {
        let mut context = crate::context::Context::new();
        let cjk = "把这张截图里的页眉配色套用到报表页，このスクリーンショットのヘッダー配色をレポートページに適用して，이 스크린샷의 헤더 색상을 보고서 페이지에 적용해 주세요";
        context.push(Message::user(cjk).with_attachment(screenshot("header-colors")));
        context.push(Message::user("").with_attachment(screenshot("bare")));
        let catalog = context.attachment_catalog(context.fork_point());

        let instruction = HandoffDocument::instruction(&HandoffPrompt {
            focus: None,
            skills: &[],
            attachments: &catalog,
        });

        assert!(instruction.contains("`attachments`: {`id`: string, `why`: string}[]"));
        assert!(
            instruction.contains("`attachment-1`: image/png, sent with the user message beginning"),
            "{instruction}"
        );
        let excerpt = catalog[0].excerpt.clone();
        assert!(excerpt.chars().count() <= 80 && excerpt.starts_with('把'));
        assert!(instruction.contains(&format!("\"{excerpt}\"")));
        assert!(
            instruction
                .contains("`attachment-2`: image/png, sent with a user message that has no text"),
            "{instruction}"
        );
    }

    #[test]
    fn the_instruction_marks_an_empty_attachment_catalog() {
        let instruction = HandoffDocument::instruction(&HandoffPrompt {
            focus: None,
            skills: &[],
            attachments: &[],
        });

        assert!(
            instruction.contains("(the conversation has no attachments; leave the list empty)")
        );
    }

    #[test]
    fn a_stored_handoff_without_attachments_still_deserializes() {
        let json = r#"{"current_task":"restyle the header","key_decisions":[],"context_files":[],"errors_fixes":[],"pending_work":["update the palette"],"recovery_hints":[],"skills":[]}"#;
        let document: HandoffDocument = serde_json::from_str(json).expect("stored handoff parses");
        assert_eq!(document.attachments, Vec::new());
    }

    #[test]
    fn handoff_markdown_renders_the_attachments_section() {
        let handoff = HandoffDocument {
            current_task: "restyle the header".to_string(),
            attachments: vec![KeptAttachment {
                id: "attachment-2".to_string(),
                why: "the palette the header must match".to_string(),
            }],
            ..HandoffDocument::default()
        };

        let markdown = handoff.render(&[]);
        assert!(markdown.contains("## Attachments"));
        assert!(markdown.contains("- the palette the header must match"));
        assert!(
            !markdown.contains("attachment-2"),
            "the catalog id means nothing after apply"
        );

        let markdown = HandoffDocument {
            current_task: "restyle the header".to_string(),
            ..HandoffDocument::default()
        }
        .render(&[]);
        assert!(
            !markdown.contains("## Attachments"),
            "the section is omitted when the handoff names none"
        );
    }

    #[test]
    fn handoff_parsing_tolerates_fences_and_commentary() {
        let response = "Sure! Here you go:\n```json\n{\"current_task\": \"ship it\", \
            \"key_decisions\": [], \"files_paths\": [], \"errors_fixes\": [], \
            \"pending_work\": [], \"recovery_hints\": []}\n```\nHope that helps.";
        let document = parse_handoff::<HandoffDocument>(response).expect("handoff parses");
        assert_eq!(document.current_task, "ship it");
    }

    #[test]
    fn empty_responses_are_reported_as_invalid() {
        let error =
            parse_handoff::<HandoffDocument>("   ").expect_err("empty response must not parse");
        assert!(matches!(error, CompactionError::Invalid { .. }));
    }

    #[test]
    fn forking_an_empty_context_is_an_error() {
        let request = LLMRequest::new(vec![Message::system("only the prefix")]);
        assert!(matches!(
            CompactionFork::<HandoffDocument>::new(&request, 0, &[], None, &[], &[]),
            Err(CompactionError::Empty)
        ));
    }

    #[test]
    fn the_fork_reproduces_the_main_request_and_appends_the_instruction() {
        use aither_core::llm::model::Parameters;

        let parameters = Parameters {
            temperature: Some(0.3),
            ..Parameters::default()
        };
        let main = LLMRequest::new(vec![
            Message::system("be useful"),
            Message::system("<tool-outputs>tail block</tool-outputs>"),
            Message::user("do the thing"),
        ])
        .with_parameters(parameters);

        let skills = [SkillCatalogEntry {
            name: "pdf".to_string(),
            description: "read PDFs".to_string(),
            instructions: "how to read PDFs".to_string(),
        }];
        let fork = CompactionFork::<HandoffDocument>::new(
            &main,
            7,
            &[],
            Some("the failing test"),
            &skills,
            &[],
        )
        .expect("fork");

        assert_eq!(fork.fork_point(), 7);
        assert_eq!(
            fork.request().parameters().temperature,
            main.parameters().temperature,
            "the compaction request reuses the main parameters"
        );
        assert_eq!(
            fork.request().tool_definitions().len(),
            main.tool_definitions().len(),
            "the compaction request carries the same tools"
        );
        assert_eq!(fork.request().messages().len(), main.messages().len() + 1);
        for (index, message) in main.messages().iter().enumerate() {
            assert_eq!(
                message.content(),
                fork.request().messages()[index].content(),
                "fork perturbed prefix message {index}"
            );
        }
        let instruction = fork
            .request()
            .messages()
            .last()
            .expect("instruction")
            .content();
        assert!(instruction.contains("Focus the handoff on: the failing test"));
        assert!(instruction.contains("pdf"), "the skill catalog is offered");
    }

    #[derive(Debug)]
    struct NoError;

    impl std::fmt::Display for NoError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("never fails")
        }
    }

    impl std::error::Error for NoError {}

    impl aither_core::llm::Classify for NoError {
        fn failure(&self) -> aither_core::llm::Failure {
            aither_core::llm::Failure::permanent()
        }
    }

    /// Answers every request with a handoff and records it.
    struct CapturingModel {
        seen: std::sync::Mutex<Vec<LLMRequest>>,
    }

    impl LanguageModel for CapturingModel {
        type Error = NoError;

        fn respond(
            &self,
            request: LLMRequest,
        ) -> impl futures_lite::Stream<Item = Result<Event, Self::Error>> + Send {
            self.seen.lock().unwrap().push(request);
            futures_lite::stream::iter([Ok(Event::Text(
                r#"{"current_task":"keep going","key_decisions":[],"context_files":[],"errors_fixes":[],"pending_work":["continue"],"recovery_hints":[],"skills":[]}"#
                    .to_string(),
            ))])
        }

        fn profile(
            &self,
        ) -> impl std::future::Future<
            Output = Result<aither_core::llm::model::Profile, Self::Error>,
        > + Send {
            std::future::ready(Ok(aither_core::llm::model::Profile::new(
                "capture",
                "test",
                "capture",
                "capturing model",
                1_000_000,
            )))
        }
    }

    /// The compaction request must reach the provider with the session's
    /// cache controls and the structured-output flag `generate` sets.
    #[tokio::test]
    async fn the_compaction_request_keeps_the_cache_controls_beside_structured_outputs() {
        use aither_core::llm::model::{
            ClaudeCacheBreakpointTarget, ClaudePromptCacheStrategy, OpenAIPromptCacheRetention,
            Parameters,
        };

        let messages = vec![
            Message::system("prefix"),
            Message::user("hello"),
            Message::assistant("hi"),
            Message::system("live tail"),
        ];
        let parameters = crate::context::PromptCache::new("session-1").apply(
            Parameters::default(),
            &messages,
            false,
            true,
            true,
        );
        let main = LLMRequest::new(messages).with_parameters(parameters);
        let fork =
            CompactionFork::<HandoffDocument>::new(&main, 0, &[], None, &[], &[]).expect("fork");
        assert!(
            fork.request()
                .messages()
                .iter()
                .all(|message| message.content() != "live tail"),
            "volatile live tail must be stripped before appending compaction instruction"
        );
        let model = CapturingModel {
            seen: std::sync::Mutex::default(),
        };
        fork.run(&model).await.expect("compaction");

        let request = model.seen.lock().unwrap().remove(0);
        let parameters = request.parameters();
        assert!(parameters.structured_outputs);
        let openai = parameters.cache.openai.as_ref().expect("openai cache");
        assert_eq!(openai.key.as_deref(), Some("session-1:0"));
        assert_eq!(openai.retention, Some(OpenAIPromptCacheRetention::Hours24));
        let ClaudePromptCacheStrategy::Explicit(breakpoints) =
            parameters.cache.claude.expect("claude cache").strategy
        else {
            panic!("expected explicit claude breakpoints");
        };
        assert_eq!(
            breakpoints.first.target,
            ClaudeCacheBreakpointTarget::LastSystem
        );
    }

    /// Replays a scripted sequence of responses across successive calls.
    struct ScriptedModel {
        responses: std::sync::Mutex<std::collections::VecDeque<String>>,
        seen: std::sync::Mutex<Vec<LLMRequest>>,
    }

    impl ScriptedModel {
        fn new(responses: impl IntoIterator<Item = &'static str>) -> Self {
            Self {
                responses: std::sync::Mutex::new(
                    responses.into_iter().map(str::to_string).collect(),
                ),
                seen: std::sync::Mutex::default(),
            }
        }
    }

    impl LanguageModel for ScriptedModel {
        type Error = NoError;

        fn respond(
            &self,
            request: LLMRequest,
        ) -> impl futures_lite::Stream<Item = Result<Event, Self::Error>> + Send {
            self.seen.lock().unwrap().push(request);
            let next = self
                .responses
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or_default();
            futures_lite::stream::iter([Ok(Event::Text(next))])
        }

        fn profile(
            &self,
        ) -> impl std::future::Future<
            Output = Result<aither_core::llm::model::Profile, Self::Error>,
        > + Send {
            std::future::ready(Ok(aither_core::llm::model::Profile::new(
                "scripted",
                "test",
                "scripted",
                "scripted model",
                1_000_000,
            )))
        }
    }

    const VALID_HANDOFF_JSON: &str = r#"{"current_task":"port libexpat","key_decisions":["use gas"],"context_files":[],"errors_fixes":["fixed stack align"],"pending_work":["finish utf16"],"recovery_hints":[],"skills":[]}"#;
    const MAP_FOR_SEQUENCE_JSON: &str = r#"{"current_task":"port libexpat","key_decisions":[],"context_files":[],"errors_fixes":{"stack":"align"},"pending_work":[],"recovery_hints":[],"skills":[]}"#;

    #[tokio::test]
    async fn compaction_recovers_from_invalid_field_type_with_structured_retry() {
        let main = LLMRequest::new(vec![Message::system("prefix"), Message::user("work")]);
        let fork =
            CompactionFork::<HandoffDocument>::new(&main, 3, &[], None, &[], &[]).expect("fork");
        let model = ScriptedModel::new([MAP_FOR_SEQUENCE_JSON, VALID_HANDOFF_JSON]);

        let completed = fork.run(&model).await.expect("retry 1 should recover");
        assert_eq!(completed.fork_point, 3);
        assert!(completed.handoff.text().contains("port libexpat"));

        let seen = std::mem::take(&mut *model.seen.lock().unwrap());
        assert_eq!(seen.len(), 2);
        assert!(
            seen[1].parameters().structured_outputs,
            "first corrective retry must keep structured output enabled"
        );
        let retry_prompt = seen[1].messages().iter().rev().nth(1).unwrap().content();
        assert!(
            retry_prompt.contains("invalid type: map, expected a sequence"),
            "retry prompt must quote the parse error: {retry_prompt}"
        );
        assert!(
            seen[1]
                .messages()
                .iter()
                .any(|m| m.role() == Role::Assistant && m.content().contains("errors_fixes")),
            "retry request should include the invalid assistant output for role alternation"
        );
    }

    #[tokio::test]
    async fn compaction_falls_back_to_second_retry_after_two_invalid_attempts() {
        let main = LLMRequest::new(vec![Message::system("prefix"), Message::user("work")]);
        let fork =
            CompactionFork::<HandoffDocument>::new(&main, 5, &[], None, &[], &[]).expect("fork");
        let empty_task = r#"{"current_task":"   ","key_decisions":[],"context_files":[],"errors_fixes":[],"pending_work":[],"recovery_hints":[],"skills":[]}"#;
        let model = ScriptedModel::new([
            MAP_FOR_SEQUENCE_JSON,
            empty_task,
            "```json\n{\"current_task\":\"recovered on fallback\",\"key_decisions\":[],\"context_files\":[],\"errors_fixes\":[],\"pending_work\":[],\"recovery_hints\":[],\"skills\":[]}\n```",
        ]);

        let completed = fork
            .run(&model)
            .await
            .expect("second fallback retry should recover");
        assert!(completed.handoff.text().contains("recovered on fallback"));

        let seen = std::mem::take(&mut *model.seen.lock().unwrap());
        assert_eq!(seen.len(), 3);
        assert!(!seen[2].parameters().structured_outputs);
    }

    #[tokio::test]
    async fn compaction_reports_invalid_when_every_retry_fails() {
        let main = LLMRequest::new(vec![Message::system("prefix"), Message::user("work")]);
        let fork =
            CompactionFork::<HandoffDocument>::new(&main, 2, &[], None, &[], &[]).expect("fork");
        let model = ScriptedModel::new([
            MAP_FOR_SEQUENCE_JSON,
            MAP_FOR_SEQUENCE_JSON,
            MAP_FOR_SEQUENCE_JSON,
        ]);

        let error = fork
            .run(&model)
            .await
            .expect_err("all invalid responses must fail");
        assert!(matches!(error, CompactionError::Invalid { .. }));
        assert_eq!(model.seen.lock().unwrap().len(), 3);
    }
}
