//! An in-memory index, for fixtures, tests and hosts that compute
//! everything up front.

use std::collections::{BTreeSet, VecDeque};
use std::sync::RwLock;

use async_trait::async_trait;

use crate::intelligence::{
    check_revision, Capabilities, CodeError, CodeIntelligence, DependencyQuery, DiagnosticQuery,
    ReferenceQuery, Result, SemanticQuery, SymbolQuery,
};
use crate::model::{
    Answer, Dependency, Diagnostic, Reference, Revision, SemanticMatch, SourceLocation, Symbol,
};

/// Everything an [`InMemoryCodeIndex`] knows, at one revision.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Snapshot {
    /// The revision it describes.
    pub revision: Revision,
    /// Declared symbols.
    pub symbols: Vec<Symbol>,
    /// Their uses.
    pub references: Vec<Reference>,
    /// Dependency edges.
    pub dependencies: Vec<Dependency>,
    /// Diagnostics.
    pub diagnostics: Vec<Diagnostic>,
    /// Passages semantic search ranks: a location and its text.
    pub passages: Vec<(SourceLocation, String)>,
}

impl Snapshot {
    /// An empty snapshot of `revision`.
    pub fn new(revision: Revision) -> Self {
        Self {
            revision,
            ..Self::default()
        }
    }
}

/// [`CodeIntelligence`] over a [`Snapshot`] the host builds and replaces as
/// the code changes. Its semantic search ranks passages by the share of the
/// query's words they contain: enough for fixtures, not a substitute for a
/// real embedding index.
#[derive(Debug, Default)]
pub struct InMemoryCodeIndex {
    snapshot: RwLock<Snapshot>,
}

impl InMemoryCodeIndex {
    /// An index over `snapshot`.
    pub fn new(snapshot: Snapshot) -> Self {
        Self {
            snapshot: RwLock::new(snapshot),
        }
    }

    /// Replace what the index knows, as when the code moves to a new
    /// revision.
    pub fn update(&self, snapshot: Snapshot) {
        *self.snapshot.write().unwrap_or_else(|p| p.into_inner()) = snapshot;
    }

    fn read<T>(&self, at: Option<&Revision>, f: impl FnOnce(&Snapshot) -> T) -> Result<T> {
        let snapshot = self.snapshot.read().unwrap_or_else(|p| p.into_inner());
        check_revision(at, &snapshot.revision)?;
        Ok(f(&snapshot))
    }
}

fn limited<T>(revision: &Revision, mut items: Vec<T>, limit: Option<usize>) -> Answer<T> {
    match limit {
        Some(limit) if items.len() > limit => {
            items.truncate(limit);
            Answer::partial(revision.clone(), items)
        }
        _ => Answer::complete(revision.clone(), items),
    }
}

fn words(text: &str) -> BTreeSet<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

#[async_trait]
impl CodeIntelligence for InMemoryCodeIndex {
    fn capabilities(&self) -> Capabilities {
        Capabilities::all()
    }

    async fn revision(&self) -> Result<Revision> {
        self.read(None, |s| s.revision.clone())
    }

    async fn symbols(&self, query: &SymbolQuery) -> Result<Answer<Symbol>> {
        let needle = query.query.to_lowercase();
        self.read(query.at.as_ref(), |s| {
            let found = s
                .symbols
                .iter()
                .filter(|sym| {
                    sym.name.to_lowercase().contains(&needle)
                        || sym.qualified_name.to_lowercase().contains(&needle)
                })
                .filter(|sym| query.kind.as_ref().is_none_or(|k| *k == sym.kind))
                .filter(|sym| {
                    query
                        .path_prefix
                        .as_ref()
                        .is_none_or(|p| sym.location.path.starts_with(p.as_str()))
                })
                .cloned()
                .collect();
            limited(&s.revision, found, query.limit)
        })
    }

    async fn references(&self, query: &ReferenceQuery) -> Result<Answer<Reference>> {
        self.read(query.at.as_ref(), |s| {
            if !s
                .symbols
                .iter()
                .any(|sym| sym.qualified_name == query.symbol)
            {
                return Err(CodeError::NotFound(query.symbol.clone()));
            }
            let found = s
                .references
                .iter()
                .filter(|r| r.symbol == query.symbol)
                .cloned()
                .collect();
            Ok(limited(&s.revision, found, query.limit))
        })?
    }

    async fn dependencies(&self, query: &DependencyQuery) -> Result<Answer<Dependency>> {
        self.read(query.at.as_ref(), |s| {
            let Some(root) = &query.root else {
                return Ok(Answer::complete(s.revision.clone(), s.dependencies.clone()));
            };
            let known = s
                .dependencies
                .iter()
                .any(|d| d.from == *root || d.to == *root);
            if !known {
                return Err(CodeError::NotFound(root.clone()));
            }
            // Breadth-first from the root, to the requested depth.
            let mut seen: BTreeSet<&str> = [root.as_str()].into();
            let mut queue: VecDeque<(&str, usize)> = [(root.as_str(), 0)].into();
            let mut edges = Vec::new();
            while let Some((node, depth)) = queue.pop_front() {
                if query.depth.is_some_and(|max| depth >= max) {
                    continue;
                }
                for edge in &s.dependencies {
                    let (here, next) = if query.reverse {
                        (&edge.to, &edge.from)
                    } else {
                        (&edge.from, &edge.to)
                    };
                    if here != node {
                        continue;
                    }
                    edges.push(edge.clone());
                    if seen.insert(next.as_str()) {
                        queue.push_back((next.as_str(), depth + 1));
                    }
                }
            }
            Ok(Answer::complete(s.revision.clone(), edges))
        })?
    }

    async fn diagnostics(&self, query: &DiagnosticQuery) -> Result<Answer<Diagnostic>> {
        self.read(query.at.as_ref(), |s| {
            let mut found: Vec<Diagnostic> = s
                .diagnostics
                .iter()
                .filter(|d| query.min_severity.is_none_or(|min| d.severity >= min))
                .filter(|d| {
                    query
                        .path_prefix
                        .as_ref()
                        .is_none_or(|p| d.location.path.starts_with(p.as_str()))
                })
                .cloned()
                .collect();
            found.sort_by_key(|d| std::cmp::Reverse(d.severity));
            limited(&s.revision, found, query.limit)
        })
    }

    async fn semantic_search(&self, query: &SemanticQuery) -> Result<Answer<SemanticMatch>> {
        let wanted = words(&query.text);
        self.read(query.at.as_ref(), |s| {
            if wanted.is_empty() {
                return Answer::complete(s.revision.clone(), Vec::new());
            }
            let mut found: Vec<SemanticMatch> = s
                .passages
                .iter()
                .filter_map(|(location, text)| {
                    let have = words(text);
                    let hits = wanted.iter().filter(|w| have.contains(*w)).count();
                    (hits > 0).then(|| SemanticMatch {
                        location: location.clone(),
                        snippet: text.clone(),
                        score: hits as f32 / wanted.len() as f32,
                    })
                })
                .collect();
            found.sort_by(|a, b| b.score.total_cmp(&a.score));
            limited(&s.revision, found, query.limit)
        })
    }
}
