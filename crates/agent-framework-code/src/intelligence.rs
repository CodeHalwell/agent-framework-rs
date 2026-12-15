//! The interface a host implements.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::model::{
    Answer, Dependency, Diagnostic, Reference, Revision, SemanticMatch, Severity, Symbol,
    SymbolKind,
};

/// Why a query was not answered.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CodeError {
    /// The host does not offer this kind of query.
    #[error("{0} is not supported by this code intelligence")]
    Unsupported(&'static str),
    /// The query asked about a revision the host is no longer at.
    #[error("asked about revision {requested}, but the workspace is at {current}")]
    StaleRevision {
        /// The revision asked about.
        requested: Revision,
        /// The revision the host is at.
        current: Revision,
    },
    /// The symbol or path is unknown.
    #[error("not found: {0}")]
    NotFound(String),
    /// The host failed.
    #[error("{0}")]
    Host(String),
}

/// The result of a query.
pub type Result<T, E = CodeError> = std::result::Result<T, E>;

/// Which queries a host answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct Capabilities {
    /// [`CodeIntelligence::symbols`].
    pub symbols: bool,
    /// [`CodeIntelligence::references`].
    pub references: bool,
    /// [`CodeIntelligence::dependencies`].
    pub dependencies: bool,
    /// [`CodeIntelligence::diagnostics`].
    pub diagnostics: bool,
    /// [`CodeIntelligence::semantic_search`].
    pub semantic_search: bool,
}

impl Capabilities {
    /// Everything.
    pub fn all() -> Self {
        Self {
            symbols: true,
            references: true,
            dependencies: true,
            diagnostics: true,
            semantic_search: true,
        }
    }
}

/// Find symbols by name.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SymbolQuery {
    /// Text the symbol's name or qualified name contains (case-insensitive
    /// by convention; the host decides how to match).
    pub query: String,
    /// Only this kind.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kind: Option<SymbolKind>,
    /// Only under this path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path_prefix: Option<String>,
    /// At most this many.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
    /// Answer about this revision, or fail with
    /// [`CodeError::StaleRevision`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<Revision>,
}

/// Find the uses of a symbol.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ReferenceQuery {
    /// The symbol's qualified name.
    pub symbol: String,
    /// At most this many.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
    /// See [`SymbolQuery::at`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<Revision>,
}

/// Walk the dependency graph.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DependencyQuery {
    /// Start here, or `None` for the whole graph.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub root: Option<String>,
    /// Follow edges at most this deep from `root` (1 = direct dependencies).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth: Option<usize>,
    /// Walk towards dependents instead of dependencies.
    #[serde(default)]
    pub reverse: bool,
    /// See [`SymbolQuery::at`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<Revision>,
}

/// List diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DiagnosticQuery {
    /// Only under this path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path_prefix: Option<String>,
    /// Only this serious or worse.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_severity: Option<Severity>,
    /// At most this many.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
    /// See [`SymbolQuery::at`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<Revision>,
}

/// Search by meaning.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SemanticQuery {
    /// What to look for, in words.
    pub text: String,
    /// At most this many.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<usize>,
    /// See [`SymbolQuery::at`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<Revision>,
}

/// Code intelligence the host supplies: an indexer, a language server, an
/// editor, a search service. This crate defines the questions and the shape
/// of the answers; the host owns how they are computed.
///
/// Every answer names the [`Revision`] it describes, and every location in
/// it carries that revision, so an agent never mistakes an answer about one
/// state of the code for another. A query with `at` set must be answered
/// about that revision or refused with [`CodeError::StaleRevision`];
/// [`check_revision`] does the comparison.
///
/// Queries a host does not support keep their default, which refuses with
/// [`CodeError::Unsupported`]; [`capabilities`](Self::capabilities) says
/// which those are.
#[async_trait]
pub trait CodeIntelligence: Send + Sync {
    /// Which queries this host answers.
    fn capabilities(&self) -> Capabilities;

    /// The revision the host is at now.
    async fn revision(&self) -> Result<Revision>;

    /// Find symbols.
    async fn symbols(&self, query: &SymbolQuery) -> Result<Answer<Symbol>> {
        let _ = query;
        Err(CodeError::Unsupported("symbol search"))
    }

    /// Find references to a symbol.
    async fn references(&self, query: &ReferenceQuery) -> Result<Answer<Reference>> {
        let _ = query;
        Err(CodeError::Unsupported("references"))
    }

    /// Walk the dependency graph; the answer's items are its edges.
    async fn dependencies(&self, query: &DependencyQuery) -> Result<Answer<Dependency>> {
        let _ = query;
        Err(CodeError::Unsupported("dependency graphs"))
    }

    /// List diagnostics.
    async fn diagnostics(&self, query: &DiagnosticQuery) -> Result<Answer<Diagnostic>> {
        let _ = query;
        Err(CodeError::Unsupported("diagnostics"))
    }

    /// Search by meaning.
    async fn semantic_search(&self, query: &SemanticQuery) -> Result<Answer<SemanticMatch>> {
        let _ = query;
        Err(CodeError::Unsupported("semantic search"))
    }
}

/// Refuse a query pinned to a revision other than `current`.
pub fn check_revision(at: Option<&Revision>, current: &Revision) -> Result<()> {
    match at {
        Some(requested) if requested != current => Err(CodeError::StaleRevision {
            requested: requested.clone(),
            current: current.clone(),
        }),
        _ => Ok(()),
    }
}
