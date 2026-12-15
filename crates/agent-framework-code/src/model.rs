//! What code intelligence answers with.

use std::fmt;

use serde::{Deserialize, Serialize};

/// The revision of the source an answer describes: a commit id, a content
/// hash of the working tree, an editor's document version. Opaque to this
/// crate; hosts choose the scheme.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Revision(pub String);

impl Revision {
    /// A revision id.
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// The id.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for Revision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A position in a file: 1-based line, 1-based column in characters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Position {
    /// The line, from 1.
    pub line: u32,
    /// The column, from 1.
    pub column: u32,
}

impl Position {
    /// A position.
    pub fn new(line: u32, column: u32) -> Self {
        Self { line, column }
    }
}

/// A span of a file at a revision.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SourceLocation {
    /// The path, relative to the workspace root, with `/` separators.
    pub path: String,
    /// Where the span starts.
    pub start: Position,
    /// Where it ends (inclusive of the last character).
    pub end: Position,
    /// The revision the span refers to.
    pub revision: Revision,
}

impl SourceLocation {
    /// A span from `start` to `end` in `path` at `revision`.
    pub fn new(
        path: impl Into<String>,
        start: Position,
        end: Position,
        revision: Revision,
    ) -> Self {
        Self {
            path: path.into(),
            start,
            end,
            revision,
        }
    }

    /// A span covering lines `first..=last` whole.
    pub fn lines(path: impl Into<String>, first: u32, last: u32, revision: Revision) -> Self {
        Self::new(
            path,
            Position::new(first, 1),
            Position::new(last, u32::MAX),
            revision,
        )
    }
}

impl fmt::Display for SourceLocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{}:{}@{}",
            self.path, self.start.line, self.start.column, self.revision
        )
    }
}

/// What kind of thing a symbol is.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SymbolKind {
    /// A module, namespace or package.
    Module,
    /// A type: struct, class, enum, interface, trait.
    Type,
    /// A function or method.
    Function,
    /// A field or property.
    Field,
    /// A constant or static.
    Constant,
    /// A variable or binding.
    Variable,
    /// Anything else, named by the host.
    Other(String),
}

/// A declared symbol.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Symbol {
    /// Its name.
    pub name: String,
    /// A name that identifies it uniquely in the workspace (a path such as
    /// `ledger::Ledger::transfer`), used to ask for its references.
    pub qualified_name: String,
    /// What kind of thing it is.
    pub kind: SymbolKind,
    /// Where it is declared.
    pub location: SourceLocation,
    /// Its signature, when the host has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub signature: Option<String>,
}

/// How a reference uses its symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceKind {
    /// The declaration itself.
    Declaration,
    /// A read.
    Read,
    /// A write.
    Write,
    /// A call.
    Call,
    /// An import or use.
    Import,
    /// Anything else.
    Other,
}

/// A use of a symbol.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Reference {
    /// The symbol's qualified name.
    pub symbol: String,
    /// How it is used.
    pub kind: ReferenceKind,
    /// Where.
    pub location: SourceLocation,
}

/// One edge of a dependency graph: `from` depends on `to`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dependency {
    /// The dependent (module, package, file: the host's granularity).
    pub from: String,
    /// What it depends on.
    pub to: String,
    /// Where the dependency is declared, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub location: Option<SourceLocation>,
}

/// How serious a diagnostic is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Severity {
    /// A hint.
    Hint,
    /// Information.
    Information,
    /// A warning.
    Warning,
    /// An error.
    Error,
}

/// A compiler, linter or analyser finding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    /// How serious.
    pub severity: Severity,
    /// The message.
    pub message: String,
    /// The tool's code for it (`E0308`, `no-unused-vars`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
    /// Which tool reported it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// Where.
    pub location: SourceLocation,
}

/// A passage semantic search found.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticMatch {
    /// Where.
    pub location: SourceLocation,
    /// The passage, or enough of it to judge.
    pub snippet: String,
    /// The host's relevance score; higher is closer.
    pub score: f32,
}

/// An answer, and the revision it describes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Answer<T> {
    /// The revision the items describe.
    pub revision: Revision,
    /// The items.
    pub items: Vec<T>,
    /// `false` when the host stopped short (a limit, an index still
    /// building), so an empty or short answer is not proof of absence.
    pub complete: bool,
}

impl<T> Answer<T> {
    /// A complete answer.
    pub fn complete(revision: Revision, items: Vec<T>) -> Self {
        Self {
            revision,
            items,
            complete: true,
        }
    }

    /// A partial answer.
    pub fn partial(revision: Revision, items: Vec<T>) -> Self {
        Self {
            revision,
            items,
            complete: false,
        }
    }
}
