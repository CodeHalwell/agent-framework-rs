use std::sync::Arc;

use agent_framework_code::{
    code_tools, CodeError, CodeIntelligence, Dependency, DependencyQuery, Diagnostic,
    DiagnosticQuery, InMemoryCodeIndex, Reference, ReferenceKind, ReferenceQuery, Revision,
    SemanticQuery, Severity, Snapshot, SourceLocation, Symbol, SymbolKind, SymbolQuery,
    CODE_REFERENCES_TOOL, CODE_SYMBOLS_TOOL,
};
use async_trait::async_trait;
use serde_json::json;

fn ledger(revision: &str) -> Snapshot {
    let rev = Revision::new(revision);
    let at = |path: &str, line: u32| SourceLocation::lines(path, line, line, rev.clone());
    let mut s = Snapshot::new(rev.clone());
    s.symbols = vec![
        Symbol {
            name: "transfer".into(),
            qualified_name: "ledger::Ledger::transfer".into(),
            kind: SymbolKind::Function,
            location: at("src/ledger.rs", 40),
            signature: Some("fn transfer(&mut self, from: Id, to: Id, amount: u64)".into()),
        },
        Symbol {
            name: "Ledger".into(),
            qualified_name: "ledger::Ledger".into(),
            kind: SymbolKind::Type,
            location: at("src/ledger.rs", 10),
            signature: None,
        },
    ];
    s.references = vec![
        Reference {
            symbol: "ledger::Ledger::transfer".into(),
            kind: ReferenceKind::Call,
            location: at("src/api.rs", 22),
        },
        Reference {
            symbol: "ledger::Ledger::transfer".into(),
            kind: ReferenceKind::Call,
            location: at("tests/transfer.rs", 8),
        },
    ];
    s.dependencies = vec![
        Dependency {
            from: "api".into(),
            to: "ledger".into(),
            location: Some(at("src/api.rs", 1)),
        },
        Dependency {
            from: "ledger".into(),
            to: "store".into(),
            location: None,
        },
        Dependency {
            from: "store".into(),
            to: "fs".into(),
            location: None,
        },
    ];
    s.diagnostics = vec![
        Diagnostic {
            severity: Severity::Warning,
            message: "unused variable `fee`".into(),
            code: Some("unused_variables".into()),
            source: Some("rustc".into()),
            location: at("src/ledger.rs", 44),
        },
        Diagnostic {
            severity: Severity::Error,
            message: "mismatched types".into(),
            code: Some("E0308".into()),
            source: Some("rustc".into()),
            location: at("src/api.rs", 22),
        },
    ];
    s.passages = vec![
        (
            SourceLocation::lines("src/ledger.rs", 40, 58, rev.clone()),
            "debit the source account and credit the destination in one transaction".into(),
        ),
        (
            SourceLocation::lines("src/store.rs", 5, 20, rev),
            "append a record to the write-ahead log".into(),
        ),
    ];
    s
}

#[tokio::test]
async fn every_answer_names_its_revision() {
    let index = InMemoryCodeIndex::new(ledger("r1"));
    let symbols = index
        .symbols(&SymbolQuery {
            query: "TRANSFER".into(),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(symbols.revision, Revision::new("r1"));
    assert_eq!(symbols.items.len(), 1);
    assert!(symbols.complete);
    assert!(symbols
        .items
        .iter()
        .all(|s| s.location.revision == symbols.revision));

    let refs = index
        .references(&ReferenceQuery {
            symbol: "ledger::Ledger::transfer".into(),
            limit: Some(1),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(refs.items.len(), 1);
    assert!(!refs.complete, "a limited answer says so");

    let diagnostics = index
        .diagnostics(&DiagnosticQuery {
            min_severity: Some(Severity::Warning),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(diagnostics.items[0].code.as_deref(), Some("E0308"));

    let found = index
        .semantic_search(&SemanticQuery {
            text: "credit an account inside a transaction".into(),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(found.items[0].location.path, "src/ledger.rs");
}

#[tokio::test]
async fn dependency_walks_follow_depth_and_direction() {
    let index = InMemoryCodeIndex::new(ledger("r1"));
    let direct = index
        .dependencies(&DependencyQuery {
            root: Some("ledger".into()),
            depth: Some(1),
            ..Default::default()
        })
        .await
        .unwrap();
    let edges: Vec<(&str, &str)> = direct
        .items
        .iter()
        .map(|d| (d.from.as_str(), d.to.as_str()))
        .collect();
    assert_eq!(edges, [("ledger", "store")]);
    let all = index
        .dependencies(&DependencyQuery {
            root: Some("ledger".into()),
            ..Default::default()
        })
        .await
        .unwrap();
    assert_eq!(all.items.len(), 2);
    let dependents = index
        .dependencies(&DependencyQuery {
            root: Some("store".into()),
            reverse: true,
            ..Default::default()
        })
        .await
        .unwrap();
    let from: Vec<&str> = dependents.items.iter().map(|d| d.from.as_str()).collect();
    assert_eq!(from, ["ledger", "api"]);
    assert!(matches!(
        index
            .dependencies(&DependencyQuery {
                root: Some("nowhere".into()),
                ..Default::default()
            })
            .await,
        Err(CodeError::NotFound(_))
    ));
}

#[tokio::test]
async fn a_query_pinned_to_an_old_revision_is_refused() {
    let index = InMemoryCodeIndex::new(ledger("r1"));
    index.update(ledger("r2"));
    let error = index
        .symbols(&SymbolQuery {
            query: "transfer".into(),
            at: Some(Revision::new("r1")),
            ..Default::default()
        })
        .await
        .unwrap_err();
    assert_eq!(
        error,
        CodeError::StaleRevision {
            requested: Revision::new("r1"),
            current: Revision::new("r2"),
        }
    );
}

/// A host that only offers symbol search.
struct SymbolsOnly(InMemoryCodeIndex);

#[async_trait]
impl CodeIntelligence for SymbolsOnly {
    fn capabilities(&self) -> agent_framework_code::Capabilities {
        agent_framework_code::Capabilities {
            symbols: true,
            ..Default::default()
        }
    }
    async fn revision(&self) -> agent_framework_code::Result<Revision> {
        self.0.revision().await
    }
    async fn symbols(
        &self,
        query: &SymbolQuery,
    ) -> agent_framework_code::Result<agent_framework_code::Answer<Symbol>> {
        self.0.symbols(query).await
    }
}

#[tokio::test]
async fn tools_follow_capabilities_and_report_revisions() {
    let partial: Arc<dyn CodeIntelligence> =
        Arc::new(SymbolsOnly(InMemoryCodeIndex::new(ledger("r1"))));
    assert!(matches!(
        partial
            .references(&ReferenceQuery::default())
            .await
            .unwrap_err(),
        CodeError::Unsupported(_)
    ));
    let tools = code_tools(partial);
    let names: Vec<&str> = tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, [CODE_SYMBOLS_TOOL]);

    let full: Arc<dyn CodeIntelligence> = Arc::new(InMemoryCodeIndex::new(ledger("r1")));
    let tools = code_tools(full);
    assert_eq!(tools.len(), 5);
    let symbols = tools.iter().find(|t| t.name == CODE_SYMBOLS_TOOL).unwrap();
    let out = symbols
        .executor
        .as_ref()
        .unwrap()
        .invoke(json!({"query": "ledger", "kind": "type"}))
        .await
        .unwrap();
    assert_eq!(out["revision"], "r1");
    assert_eq!(out["items"][0]["qualified_name"], "ledger::Ledger");
    assert_eq!(out["items"][0]["location"]["revision"], "r1");

    let refs = tools
        .iter()
        .find(|t| t.name == CODE_REFERENCES_TOOL)
        .unwrap();
    let stale = refs
        .executor
        .as_ref()
        .unwrap()
        .invoke(json!({"symbol": "ledger::Ledger::transfer", "at": "r0"}))
        .await
        .unwrap_err();
    assert!(stale.to_string().contains("workspace is at r1"), "{stale}");
}
