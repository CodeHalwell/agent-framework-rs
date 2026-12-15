//! Code intelligence for agent-framework-rs.
//!
//! Agents that change code do better when they can ask where a symbol is
//! declared, who uses it, what a module depends on, what the compiler
//! thinks, and where something is implemented. The machinery that answers
//! those questions (indexers, language servers, editors, search services,
//! embedding stores) belongs to the host. This crate defines the questions
//! and the shape of the answers:
//!
//! * [`CodeIntelligence`]: the trait a host implements, one method per kind
//!   of query, each optional.
//! * Every [`Answer`] names the [`Revision`] it describes, and every
//!   [`SourceLocation`] in it carries that revision. A query may pin a
//!   revision with `at`; a host that has moved on refuses it with
//!   [`CodeError::StaleRevision`] rather than answering about different
//!   code.
//! * [`code_tools`] exposes a host's supported queries to an agent as
//!   read-only tools.
//! * [`InMemoryCodeIndex`] answers from a [`Snapshot`] the host builds, for
//!   fixtures and tests.
//!
//! ```
//! use std::sync::Arc;
//!
//! use agent_framework_code::{
//!     code_tools, CodeIntelligence, InMemoryCodeIndex, Revision, Snapshot, SourceLocation,
//!     Symbol, SymbolKind, SymbolQuery,
//! };
//!
//! # tokio_test_block_on(async {
//! let revision = Revision::new("3f2a9c1");
//! let mut snapshot = Snapshot::new(revision.clone());
//! snapshot.symbols.push(Symbol {
//!     name: "transfer".into(),
//!     qualified_name: "ledger::Ledger::transfer".into(),
//!     kind: SymbolKind::Function,
//!     location: SourceLocation::lines("src/ledger.rs", 40, 58, revision.clone()),
//!     signature: Some("fn transfer(&mut self, from: AccountId, to: AccountId, amount: u64)".into()),
//! });
//! let index = Arc::new(InMemoryCodeIndex::new(snapshot));
//! let found = index
//!     .symbols(&SymbolQuery { query: "transfer".into(), ..Default::default() })
//!     .await
//!     .unwrap();
//! assert_eq!(found.items[0].location.revision, revision);
//! assert_eq!(code_tools(index).len(), 5);
//! # });
//! # fn tokio_test_block_on<F: std::future::Future>(f: F) -> F::Output {
//! #     tokio::runtime::Builder::new_current_thread().build().unwrap().block_on(f)
//! # }
//! ```

#![cfg_attr(docsrs, feature(doc_cfg))]

mod intelligence;
mod memory;
mod model;
mod tools;

pub use intelligence::{
    check_revision, Capabilities, CodeError, CodeIntelligence, DependencyQuery, DiagnosticQuery,
    ReferenceQuery, Result, SemanticQuery, SymbolQuery,
};
pub use memory::{InMemoryCodeIndex, Snapshot};
pub use model::{
    Answer, Dependency, Diagnostic, Position, Reference, ReferenceKind, Revision, SemanticMatch,
    Severity, SourceLocation, Symbol, SymbolKind,
};
pub use tools::{
    code_tools, CODE_DEPENDENCIES_TOOL, CODE_DIAGNOSTICS_TOOL, CODE_REFERENCES_TOOL,
    CODE_SEARCH_TOOL, CODE_SYMBOLS_TOOL,
};
