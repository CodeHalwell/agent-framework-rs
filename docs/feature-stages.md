# Feature stages

Upstream stages its APIs. Python marks a surface with
`@experimental(ExperimentalFeature.X)` and warns on use, while .NET puts it
behind `[Experimental("MAAI001")]`, a compile-time diagnostic. Either way,
the API carries no compatibility promise until upstream says it is stable.

This port does the same with **cargo features**. An experimental surface
compiles only when its `experimental-*` feature is on. Like .NET, that makes
it an explicit opt-in at build time. Nothing behind such a feature is
covered by semver: it can change or disappear in any minor release, as it
can upstream.

## Rules

- **Naming:** a feature is named `experimental-<id>`, where `<id>` is the
  Python `ExperimentalFeature` id in kebab case (`VECTOR_STORES` becomes
  `experimental-vector-stores`). One upstream id gives one feature name,
  whichever crates declare it.
- **Defaults:** an `experimental-*` feature is never in a crate's `default`
  set and never in the umbrella crate's `full`, directly or through another
  feature or a dependency's feature. The umbrella's
  `experimental` feature turns them all on.
- **Forwarding:** a crate whose experimental surface builds on another
  crate's enables that crate's feature of the same name: any crate that
  declares `experimental-x` and depends on another crate declaring it
  forwards it (`dep/experimental-x` or `dep?/experimental-x`). The umbrella
  crate re-exposes every `experimental-*` feature under the same name.
- **Docs:** each gated item carries `doc(cfg(...))`, so docs.rs (built with
  all features) labels it with the feature it needs.
- **Release candidates:** upstream's release-candidate stage
  (`ReleaseCandidateFeature`, currently empty) stays behind the same
  `experimental-*` gate until upstream declares the surface stable. A
  release candidate can still change, so it carries no promise here either.
- **Graduating:** when upstream drops the marker, remove the feature and its
  `cfg`s in the same PR that ports the change. Note it in the changelog,
  because code that enabled the feature must stop naming it.
- **Enforcement:** `cargo xtask features check` checks these rules against
  every `Cargo.toml` and the table below, and runs in CI.

## Current features

<!-- feature-table: kept in sync by `cargo xtask features check` -->
| Feature | Upstream id | Crates | What it gates |
|---|---|---|---|
| `experimental-vector-stores` | `VECTOR_STORES` | `agent-framework-core`, `agent-framework-cosmos`, `agent-framework-azure-ai-search`, `agent-framework-redis`, `agent-framework-qdrant`, `agent-framework-postgres`, `agent-framework-duckdb`, `agent-framework-sql-server`, `agent-framework-mongodb`, `agent-framework-azure-documentdb` | `agent_framework_core::vectors` (stores, collections, portable filters, the vector-collection tools provider), `CosmosVectorStore`, `AzureAISearchStore`, `RedisVectorStore`, `agent-framework-qdrant`, `agent-framework-postgres`, `agent-framework-duckdb`, `agent-framework-sql-server`, `agent-framework-mongodb` and `agent-framework-azure-documentdb` (the whole crates) |
| `experimental-file-history` | `FILE_HISTORY` | `agent-framework-core` | `history::FileHistoryProvider` |
| `experimental-progressive-tools` | `PROGRESSIVE_TOOLS` | `agent-framework-core` | `middleware::LiveToolList` and `FunctionInvocationContext::{tools, with_tools, add_tools, remove_tools}`. The function-calling loop still uses the live list internally, so behaviour is unchanged; only the public handle is gated. |
| `experimental-fides` | `FIDES` | `agent-framework-core` | `agent_framework_mcp::security` (its `fides` feature: `SecureMcpToolProxy`, `McpSecurityPolicy`, `_meta.ifc` result labels); `agent_framework_core::security`: content labels (`ContentLabel`, `combine_labels`, `check_confidentiality_allowed`), `LabelTrackingFunctionMiddleware`, `PolicyEnforcementFunctionMiddleware`, the `quarantined_llm` / `inspect_variable` security tools, `SecureAgentConfig` and the MCP annotation mapping |
| `experimental-computer-use` | `COMPUTER_USE` | `agent-framework-core`, `agent-framework-openai`, `agent-framework-foundry-hosting` | the computer-use content constructors and validation (`ComputerToolCallContent::new` / `validate_result`, `ComputerToolResultContent::new`), `tools::hosted_computer`, the `AgentExecutor` computer-use pause (`workflow::ComputerUseRequest`), the OpenAI Responses `computer_call` / `computer_call_output` mapping, and the Foundry host's computer items |
| `experimental-agent-hooks` | `AGENT_HOOKS` | `agent-framework-core` | `agent_framework_core::agent_hooks` (the AGENT-HOOKS-0.1 interception types, emitter and the `AgentHooks` enforcement bundle), `AgentBuilder::build_with_agent_hooks` and `Error::InterceptionBlocked` |
| `experimental-harness` | `HARNESS` | `agent-framework-core`, `agent-framework-learning` | `agent_framework_core::harness`: `LoopAgent` (with `Judge` and `todos_remaining`), `TodoProvider`, `ToolApprovalAgent`, `AgentModeProvider`, the file store (`AgentFileStore`, `InMemoryAgentFileStore`, `FileSystemAgentFileStore`), `FileAccessProvider`, `FileMemoryProvider`, `TodoFileStore`, `BackgroundAgentsProvider`, `MemoryContextProvider` (with `MemoryFileStore`) and `create_harness_agent` (`HarnessAgent`); `agent_framework_learning::bridges::harness`, which turns a judge's verdict into a verification signal |
| `experimental-evals` | `EVALS` | `agent-framework-core`, `agent-framework-learning` | `agent_framework_core::evaluation`: `EvalItem`, `Evaluator`, `LocalEvaluator` and its checks, `EvalResults` with the CI assertions, `evaluate_agent` and `evaluate_workflow`; also `agent_framework_foundry::evals::FoundryEvals`, behind that crate's `evals` feature, which turns this one on; and `agent_framework_learning::bridges::evals`, which turns evaluation results into verification signals |
| `experimental-session-store` | `SESSION_STORE` | `agent-framework-core` | `agent_framework_core::session_store` (`AgentSessionStore`, `AgentSessionStoreKey`, `InMemoryAgentSessionStore`, `FileAgentSessionStore`, `serialize_session`, `deserialize_session`) and `ContextProvider::snapshot_history` |
| `experimental-declarative-agents` | `DECLARATIVE_AGENTS` | `agent-framework-declarative` | The whole crate, which is empty without it |
<!-- /feature-table -->

## Upstream experimental ids with no gated Rust surface

| Upstream id | Why there is no feature |
|---|---|
| `TO_PROMPT_AGENT` | `FoundryAgent::to_prompt_agent` returns the definition the agent was built from. That is a getter, not upstream's conversion of an arbitrary agent. |
| `EVALS`, `FIDES`, `COMPUTER_USE`, `FUNCTIONAL_WORKFLOWS`, `MCP_LONG_RUNNING_TASKS`, `MCP_SKILLS`, `FOUNDRY_TOOLS`, `FOUNDRY_PREVIEW_TOOLS` | Not ported yet. Whichever lands first adds its `experimental-*` feature here. |
