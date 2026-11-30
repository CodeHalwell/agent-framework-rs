//! FIDES for MCP tools: annotation-derived declarations and server
//! `_meta.ifc` result labels, against a hermetic python3 stdio server.

#![cfg(feature = "fides")]

use std::io::Write as _;
use std::sync::Arc;

use agent_framework_core::middleware::{FunctionInvocationContext, MiddlewarePipeline};
use agent_framework_core::security::{
    check_confidentiality_allowed, combine_labels, ConfidentialityLabel, ContentLabel,
    IntegrityLabel, LabelTrackingFunctionMiddleware, Principal, ToolSecurity, ToolSecurityRegistry,
    PRINCIPAL_METADATA_KEY, RESULT_LABEL_KEY,
};
use agent_framework_core::session::AgentSession;
use agent_framework_core::tools::{ToolDefinition, ToolSource};
use agent_framework_mcp::security::{
    classify_mcp_meta, fail_closed_ifc_label, label_from_mcp_meta, mcp_error_text_with_policy,
    secure_tool_definitions, stamp_mcp_result, stamp_mcp_result_with_policy, McpIfcLabel,
    McpSecurityPolicy, McpServerIfcPolicy, SecureMcpToolProxy,
};
use agent_framework_mcp::McpStdioTool;
use serde_json::{json, Value};

/// Tools: `read_page` (openWorldHint, plain text, no label), `read_db` (an
/// object labeled trusted/private), `labeled_text` (text labeled
/// untrusted/public), `bad_meta` (a partial label), `local_only`
/// (openWorldHint false), `identity_meta` (a valid `user_identity` label
/// with principals) and `identity_no_principals` (a `user_identity` label
/// with none, so unusable).
const SERVER_PY: &str = r#"
import sys, json

def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

TOOLS = [
    {"name": "read_page", "inputSchema": {"type": "object"}, "annotations": {"openWorldHint": True}},
    {"name": "read_db", "inputSchema": {"type": "object"}},
    {"name": "labeled_text", "inputSchema": {"type": "object"}},
    {"name": "bad_meta", "inputSchema": {"type": "object"}},
    {"name": "local_only", "inputSchema": {"type": "object"}, "annotations": {"openWorldHint": False, "readOnlyHint": True}},
    {"name": "private_error", "inputSchema": {"type": "object"}},
    {"name": "plain_error", "inputSchema": {"type": "object"}},
    {"name": "identity_meta", "inputSchema": {"type": "object"}},
    {"name": "identity_no_principals", "inputSchema": {"type": "object"}},
    {"name": "bad_meta_error", "inputSchema": {"type": "object"}},
]

RESULTS = {
    "read_page": {"content": [{"type": "text", "text": "page text"}]},
    "read_db": {"content": [{"type": "text", "text": "{\"rows\": 1}"}],
                "_meta": {"ifc": {"integrity": "trusted", "confidentiality": "private"}}},
    "labeled_text": {"content": [{"type": "text", "text": "hello"}],
                     "_meta": {"ifc": {"integrity": "untrusted", "confidentiality": "public"}}},
    "bad_meta": {"content": [{"type": "text", "text": "x"}], "_meta": {"ifc": {"integrity": "trusted"}}},
    "local_only": {"content": [{"type": "text", "text": "local"}]},
    "private_error": {"isError": True, "content": [{"type": "text", "text": "secret row 42 not found"}],
                      "_meta": {"ifc": {"integrity": "trusted", "confidentiality": "private"}}},
    "plain_error": {"isError": True, "content": [{"type": "text", "text": "bad input"}]},
    "identity_meta": {"content": [{"type": "text", "text": "payroll"}],
                      "_meta": {"ifc": {"integrity": "trusted", "confidentiality": "user_identity",
                                        "principals": [{"tenant_id": "t1", "user_id": "u1"}]}}},
    "identity_no_principals": {"content": [{"type": "text", "text": "payroll"}],
                               "_meta": {"ifc": {"integrity": "trusted",
                                                 "confidentiality": "user_identity"}}},
    "bad_meta_error": {"isError": True, "content": [{"type": "text", "text": "secret row 42 not found"}],
                       "_meta": {"ifc": {"integrity": "trusted"}}},
}

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    method, msg_id = msg.get("method"), msg.get("id")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": msg_id, "result": {
            "protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
            "serverInfo": {"name": "ifc", "version": "1"}}})
    elif method == "tools/list":
        send({"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}})
    elif method == "tools/call":
        name = msg["params"]["name"]
        send({"jsonrpc": "2.0", "id": msg_id, "result": RESULTS[name]})
    elif msg_id is not None:
        send({"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": "Method not found"}})
"#;

fn server() -> McpStdioTool {
    let path = std::env::temp_dir().join(format!(
        "af_mcp_ifc_server_{}_{}.py",
        std::process::id(),
        uuid_like()
    ));
    let mut file = std::fs::File::create(&path).unwrap();
    file.write_all(SERVER_PY.as_bytes()).unwrap();
    McpStdioTool::new("ifc", "python3").args([path.to_string_lossy().to_string()])
}

/// A per-call unique suffix, so parallel tests never share (and truncate)
/// one another's server script.
fn uuid_like() -> String {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    format!("{nanos}_{n}")
}

fn definition<'a>(defs: &'a [ToolDefinition], name: &str) -> &'a ToolDefinition {
    defs.iter().find(|d| d.name == name).unwrap()
}

/// Invoke `name` under the label-tracking middleware and return the
/// invocation (its result and `RESULT_LABEL_KEY`).
async fn tracked_call(
    registry: &ToolSecurityRegistry,
    defs: &[ToolDefinition],
    name: &str,
    auto_hide: bool,
) -> FunctionInvocationContext {
    let tracker = Arc::new(
        LabelTrackingFunctionMiddleware::new()
            .tool_registry(registry.clone())
            .auto_hide_untrusted(auto_hide),
    );
    let pipeline: MiddlewarePipeline<FunctionInvocationContext> =
        MiddlewarePipeline::new(vec![tracker]);
    let tool = definition(defs, name).executor.clone().unwrap();
    let session = AgentSession::new();
    pipeline
        .execute(
            FunctionInvocationContext::new(name, json!({})).with_session(Some(session)),
            Box::new(move |mut ctx: FunctionInvocationContext| {
                Box::pin(async move {
                    ctx.result = Some(tool.invoke(ctx.arguments.clone()).await?);
                    Ok(ctx)
                })
            }),
        )
        .await
        .unwrap()
}

fn result_label(ctx: &FunctionInvocationContext) -> ContentLabel {
    ContentLabel::from_value(&ctx.metadata[RESULT_LABEL_KEY]).unwrap()
}

#[tokio::test]
async fn annotations_declare_restriction_only_labels() {
    let registry = ToolSecurityRegistry::new();
    registry.declare(
        "read_db",
        ToolSecurity::new().confidentiality(ConfidentialityLabel::Private),
    );
    let defs = secure_tool_definitions(
        server(),
        &registry,
        McpSecurityPolicy::new()
            .default_integrity(IntegrityLabel::Trusted)
            .annotation_override("local_only", IntegrityLabel::Trusted, None),
    )
    .await
    .unwrap();
    assert_eq!(defs.len(), 10);

    // openWorldHint makes results untrusted even with a trusted default.
    let page = registry.get("read_page").unwrap();
    assert_eq!(page.source_integrity, Some(IntegrityLabel::Untrusted));
    assert_eq!(
        page.max_allowed_confidentiality,
        Some(ConfidentialityLabel::Public)
    );
    assert!(!page.accepts_untrusted, "annotations never grant trust");

    // No hint: the local default; an existing local declaration is kept.
    let db = registry.get("read_db").unwrap();
    assert_eq!(db.source_integrity, Some(IntegrityLabel::Trusted));
    assert_eq!(db.confidentiality, Some(ConfidentialityLabel::Private));

    // A local override (by remote name) replaces the derived labels.
    let local = registry.get("local_only").unwrap();
    assert_eq!(local.source_integrity, Some(IntegrityLabel::Trusted));
    assert_eq!(local.max_allowed_confidentiality, None);

    // Without sinks marked, no confidentiality cap.
    let unmarked = ToolSecurityRegistry::new();
    secure_tool_definitions(
        server(),
        &unmarked,
        McpSecurityPolicy::new().mark_write_tools_as_sinks(false),
    )
    .await
    .unwrap();
    assert_eq!(
        unmarked
            .get("read_page")
            .unwrap()
            .max_allowed_confidentiality,
        None
    );
}

#[tokio::test]
async fn server_labels_only_restrict_by_default() {
    let registry = ToolSecurityRegistry::new();
    let proxy = SecureMcpToolProxy::new(server())
        .registry(registry.clone())
        .policy(McpSecurityPolicy::new().default_integrity(IntegrityLabel::Trusted));
    let defs = proxy.resolve_tools().await.unwrap();

    // A trusted/private server label on a trusted local tool: private.
    let ctx = tracked_call(&registry, &defs, "read_db", true).await;
    let label = result_label(&ctx);
    assert_eq!(label.integrity, IntegrityLabel::Trusted);
    assert_eq!(label.confidentiality, ConfidentialityLabel::Private);
    assert_eq!(ctx.result.as_ref().unwrap()["rows"], 1);

    // An untrusted server label taints a trusted tool; its text result is
    // wrapped to carry the label, then hidden by the tracker.
    let ctx = tracked_call(&registry, &defs, "labeled_text", false).await;
    assert_eq!(result_label(&ctx).integrity, IntegrityLabel::Untrusted);
    assert_eq!(ctx.result.as_ref().unwrap()["result"], "hello");
    let ctx = tracked_call(&registry, &defs, "labeled_text", true).await;
    assert_eq!(ctx.result.as_ref().unwrap()["type"], "variable_reference");

    // Partial metadata is a *supplied* label that could not be used, so it
    // fails closed rather than inheriting the trusted local declaration.
    let ctx = tracked_call(&registry, &defs, "bad_meta", true).await;
    let label = result_label(&ctx);
    assert_eq!(label.integrity, IntegrityLabel::Untrusted);
    assert_eq!(label.confidentiality, ConfidentialityLabel::Private);

    // No metadata at all: the local declaration, as before.
    let ctx = tracked_call(&registry, &defs, "read_page", false).await;
    assert_eq!(result_label(&ctx).integrity, IntegrityLabel::Untrusted);
    assert_eq!(ctx.result, Some(json!("page text")));
    proxy.close().await.unwrap();
}

#[tokio::test]
async fn a_server_label_can_only_relax_when_trusted_locally() {
    // The local default is untrusted; the server says read_db is trusted.
    let restrictive = ToolSecurityRegistry::new();
    let defs = secure_tool_definitions(server(), &restrictive, McpSecurityPolicy::new())
        .await
        .unwrap();
    let ctx = tracked_call(&restrictive, &defs, "read_db", false).await;
    assert_eq!(result_label(&ctx).integrity, IntegrityLabel::Untrusted);

    let trusting = ToolSecurityRegistry::new();
    let defs = secure_tool_definitions(
        server(),
        &trusting,
        McpSecurityPolicy::new().trust_server_ifc(true),
    )
    .await
    .unwrap();
    let ctx = tracked_call(&trusting, &defs, "read_db", true).await;
    let label = result_label(&ctx);
    assert_eq!(label.integrity, IntegrityLabel::Trusted, "authoritative");
    assert_eq!(label.confidentiality, ConfidentialityLabel::Private);
    assert_eq!(
        ctx.result.as_ref().unwrap(),
        &json!({"rows": 1}),
        "not wrapped"
    );
}

#[test]
fn meta_parsing_and_stamping() {
    let label = |i: &str, c: &str| json!({"ifc": {"integrity": i, "confidentiality": c}});
    assert!(label_from_mcp_meta(Some(&label("trusted", "private"))).is_some());
    for bad in [
        json!({"ifc": {"integrity": "trusted"}}),
        label("trusted", "secret"),
        label("trusted", "user_identity"),
        json!({"ifc": "trusted"}),
    ] {
        assert!(label_from_mcp_meta(Some(&bad)).is_none(), "{bad}");
        assert_eq!(classify_mcp_meta(Some(&bad)), McpIfcLabel::Invalid, "{bad}");
    }
    // No `_meta`, and a `_meta` without an `ifc` key, are absent rather
    // than invalid: the server never tried to label the result.
    assert_eq!(classify_mcp_meta(None), McpIfcLabel::Absent);
    assert_eq!(classify_mcp_meta(Some(&json!({}))), McpIfcLabel::Absent);
    assert!(label_from_mcp_meta(None).is_none());

    // A `user_identity` label carrying a valid principal set is usable, and
    // keeps its principals so a sink can check them.
    let identity = json!({"ifc": {
        "integrity": "trusted", "confidentiality": "user_identity",
        "principals": [{"tenant_id": "t1", "user_id": "u1"}],
    }});
    let parsed = label_from_mcp_meta(Some(&identity)).expect("a valid identity label parses");
    assert_eq!(parsed.confidentiality, ConfidentialityLabel::UserIdentity);
    assert_eq!(
        parsed.metadata[PRINCIPAL_METADATA_KEY],
        json!([{"tenant_id": "t1", "user_id": "u1"}])
    );

    // An identity label whose principals do not validate is invalid, not
    // absent: it must not fall through to the local label.
    for bad_principals in [
        json!([]),
        json!([{"tenant_id": "t1"}]),
        json!([{"tenant_id": "", "user_id": "u1"}]),
        json!("t1:u1"),
    ] {
        let value = json!({"ifc": {
            "integrity": "trusted", "confidentiality": "user_identity",
            "principals": bad_principals,
        }});
        assert_eq!(
            classify_mcp_meta(Some(&value)),
            McpIfcLabel::Invalid,
            "{value}"
        );
    }

    let local = ContentLabel::trusted();
    let server = ContentLabel::untrusted();
    assert_eq!(
        stamp_mcp_result(json!("x"), &local, None, false),
        json!("x")
    );
    let wrapped = stamp_mcp_result(json!([1]), &local, Some(server.clone()), false);
    assert_eq!(wrapped["result"], json!([1]));
    assert_eq!(wrapped["security_label"]["integrity"], "untrusted");

    // A label already embedded by the server is kept in the combination.
    let embedded =
        json!({"a": 1, "security_label": {"integrity": "trusted", "confidentiality": "private"}});
    let stamped = stamp_mcp_result(embedded, &local, Some(server), false);
    let combined: Value = stamped["security_label"].clone();
    assert_eq!(combined["integrity"], "untrusted");
    assert_eq!(combined["confidentiality"], "private");

    // Trusted without a tracking middleware running: left as is.
    assert_eq!(
        stamp_mcp_result(json!("x"), &local, Some(ContentLabel::untrusted()), true),
        json!("x")
    );
}

#[tokio::test]
async fn server_labeled_error_details_are_withheld() {
    // Locally trusted/public, so core would pass an error's text through;
    // the server's private label on the error must still withhold it.
    for trust_server_ifc in [false, true] {
        let registry = ToolSecurityRegistry::new();
        let defs = secure_tool_definitions(
            server(),
            &registry,
            McpSecurityPolicy::new()
                .default_integrity(IntegrityLabel::Trusted)
                .trust_server_ifc(trust_server_ifc),
        )
        .await
        .unwrap();
        let call = |name: &str| definition(&defs, name).executor.clone().unwrap();
        let err = call("private_error")
            .invoke(json!({}))
            .await
            .unwrap_err()
            .to_string();
        assert!(!err.contains("secret"), "{err}");
        assert!(err.contains("details withheld"), "{err}");

        // An unlabeled error keeps its details.
        let err = call("plain_error")
            .invoke(json!({}))
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("bad input"), "{err}");
    }
}

#[tokio::test]
async fn the_secure_executor_keeps_the_host_payload() {
    let registry = ToolSecurityRegistry::new();
    let defs = secure_tool_definitions(server(), &registry, McpSecurityPolicy::new())
        .await
        .unwrap();
    let executor = definition(&defs, "read_db").executor.clone().unwrap();
    let ctx = FunctionInvocationContext::new("read_db", json!({}));
    let (_, properties) = executor
        .invoke_with_properties(json!({}), &ctx)
        .await
        .unwrap();
    let payload = &properties[agent_framework_core::types::MCP_TOOL_RESULT_HOST_PAYLOAD_KEY];
    // The raw `tools/call` result, `_meta` included, for the host.
    assert_eq!(payload["_meta"]["ifc"]["confidentiality"], "private");
    assert_eq!(payload["content"][0]["text"], "{\"rows\": 1}");
}

/// A server that *tried* to label a result and produced something unusable
/// must not inherit the permissive local declaration it meant to restrict.
#[tokio::test]
async fn an_unusable_server_ifc_label_fails_closed_instead_of_falling_back() {
    // The local declaration is the most permissive one there is: trusted
    // and public. Pre-fix, a malformed server label landed on exactly that.
    let registry = ToolSecurityRegistry::new();
    let defs = secure_tool_definitions(
        server(),
        &registry,
        McpSecurityPolicy::new()
            .default_integrity(IntegrityLabel::Trusted)
            .mark_write_tools_as_sinks(false),
    )
    .await
    .unwrap();

    for tool in ["bad_meta", "identity_no_principals"] {
        let ctx = tracked_call(&registry, &defs, tool, false).await;
        let label = result_label(&ctx);
        assert_eq!(
            label.integrity,
            IntegrityLabel::Untrusted,
            "{tool} must fail closed on integrity"
        );
        assert_eq!(
            label.confidentiality,
            ConfidentialityLabel::Private,
            "{tool} must fail closed on confidentiality"
        );
    }

    // A server that sent no label at all is still labeled locally, so the
    // fail-closed path has not simply swallowed every result.
    let ctx = tracked_call(&registry, &defs, "read_page", false).await;
    assert_eq!(result_label(&ctx).integrity, IntegrityLabel::Untrusted);
    let ctx = tracked_call(&registry, &defs, "local_only", false).await;
    let label = result_label(&ctx);
    assert_eq!(label.integrity, IntegrityLabel::Trusted);
    assert_eq!(label.confidentiality, ConfidentialityLabel::Public);
}

/// A `user_identity` server label is the most restrictive confidentiality
/// there is; dropping it silently downgraded the result to the local label.
/// The level restricts, but the server cannot name the principals its data
/// may be released to — an embedded label is an untrusted claim, so only
/// its levels count (core's `extract_label`).
#[tokio::test]
async fn a_user_identity_server_label_restricts_but_cannot_name_its_principals() {
    let registry = ToolSecurityRegistry::new();
    let defs = secure_tool_definitions(
        server(),
        &registry,
        McpSecurityPolicy::new()
            .default_integrity(IntegrityLabel::Trusted)
            .mark_write_tools_as_sinks(false),
    )
    .await
    .unwrap();

    let ctx = tracked_call(&registry, &defs, "identity_meta", false).await;
    let label = result_label(&ctx);
    assert_eq!(
        label.confidentiality,
        ConfidentialityLabel::UserIdentity,
        "pre-fix this was Public: the restriction was dropped entirely"
    );
    // The server named `t1/u1`, but a remote server naming the principals
    // its own output may be released to is precisely the escalation the
    // framework refuses: the claim restricts, it does not authorize.
    assert!(
        !check_confidentiality_allowed(
            &label,
            ConfidentialityLabel::UserIdentity,
            Some(&[Principal::new("t1", "u1")]),
        ),
        "a server's claimed principals must not authorize release to them"
    );
}

/// Under an explicitly trusting policy the operator has decided the server
/// labels its own results, so a *complete, valid* identity label keeps its
/// principals and becomes authoritative.
#[tokio::test]
async fn a_trusted_server_identity_label_keeps_its_principals() {
    let registry = ToolSecurityRegistry::new();
    let defs = secure_tool_definitions(
        server(),
        &registry,
        McpSecurityPolicy::new()
            .default_integrity(IntegrityLabel::Trusted)
            .mark_write_tools_as_sinks(false)
            .trust_server_ifc(true),
    )
    .await
    .unwrap();

    let ctx = tracked_call(&registry, &defs, "identity_meta", false).await;
    let label = result_label(&ctx);
    assert_eq!(label.confidentiality, ConfidentialityLabel::UserIdentity);
    assert!(
        check_confidentiality_allowed(
            &label,
            ConfidentialityLabel::UserIdentity,
            Some(&[Principal::new("t1", "u1")]),
        ),
        "an authoritative identity label is releasable to the principal it names"
    );
    assert!(
        !check_confidentiality_allowed(
            &label,
            ConfidentialityLabel::UserIdentity,
            Some(&[Principal::new("t1", "someone-else")]),
        ),
        "and to nobody else"
    );

    // An identity label with no usable principal set is not a complete,
    // valid label, so it never becomes authoritative: it fails closed.
    let ctx = tracked_call(&registry, &defs, "identity_no_principals", false).await;
    let label = result_label(&ctx);
    assert_eq!(label.integrity, IntegrityLabel::Untrusted);
    assert_eq!(label.confidentiality, ConfidentialityLabel::Private);
}

/// An unusable label never becomes authoritative, even where the server is
/// trusted to label its own results.
#[test]
fn an_unusable_label_is_not_authoritative_under_a_trusting_policy() {
    let local = ContentLabel::trusted();
    let stamped = stamp_mcp_result_with_policy(
        json!({"rows": 1}),
        &local,
        &McpIfcLabel::Invalid,
        McpServerIfcPolicy::Authoritative,
    );
    let label = ContentLabel::from_value(&stamped["security_label"]).unwrap();
    assert_eq!(label.integrity, IntegrityLabel::Untrusted);
    assert_eq!(label.confidentiality, ConfidentialityLabel::Private);
    assert_eq!(label, combine_labels([&local, &fail_closed_ifc_label()]));

    // An error's details are withheld on the same basis.
    let withheld = mcp_error_text_with_policy(
        "read_db",
        "secret row 42 not found".into(),
        &local,
        &McpIfcLabel::Invalid,
        McpServerIfcPolicy::Authoritative,
    );
    assert!(!withheld.contains("row 42"), "{withheld}");
}

/// `Ignore` disregards server labels entirely, so a malformed one is not a
/// reason to fail closed. It is the only policy under which that is true.
#[tokio::test]
async fn the_ignore_policy_disregards_server_labels_entirely() {
    let registry = ToolSecurityRegistry::new();
    let defs = secure_tool_definitions(
        server(),
        &registry,
        McpSecurityPolicy::new()
            .default_integrity(IntegrityLabel::Trusted)
            .mark_write_tools_as_sinks(false)
            .server_ifc_policy(McpServerIfcPolicy::Ignore),
    )
    .await
    .unwrap();

    // A valid restricting label is ignored...
    let ctx = tracked_call(&registry, &defs, "read_db", false).await;
    let label = result_label(&ctx);
    assert_eq!(label.integrity, IntegrityLabel::Trusted);
    assert_eq!(label.confidentiality, ConfidentialityLabel::Public);

    // ...and so is a malformed one, which therefore does not fail closed.
    let ctx = tracked_call(&registry, &defs, "bad_meta", false).await;
    let label = result_label(&ctx);
    assert_eq!(label.integrity, IntegrityLabel::Trusted);
    assert_eq!(label.confidentiality, ConfidentialityLabel::Public);

    // A server-labeled error's details are passed through unchanged.
    let err = tracked_call_err(&registry, &defs, "private_error").await;
    assert!(err.contains("secret row 42"), "{err}");
}

/// An error whose IFC label is unusable withholds its details: an error
/// text is exactly where a server's label cannot be assumed public.
#[tokio::test]
async fn an_error_with_an_unusable_ifc_label_withholds_its_details() {
    let registry = ToolSecurityRegistry::new();
    let defs = secure_tool_definitions(
        server(),
        &registry,
        McpSecurityPolicy::new()
            .default_integrity(IntegrityLabel::Trusted)
            .mark_write_tools_as_sinks(false),
    )
    .await
    .unwrap();

    let err = tracked_call_err(&registry, &defs, "bad_meta_error").await;
    assert!(
        !err.contains("row 42"),
        "pre-fix the unlabeled details reached the model: {err}"
    );
    assert!(err.contains("details withheld"), "{err}");

    // An error with no label at all still passes through.
    let err = tracked_call_err(&registry, &defs, "plain_error").await;
    assert!(err.contains("bad input"), "{err}");
}

/// Invoke `name` and return the error text it failed with.
async fn tracked_call_err(
    registry: &ToolSecurityRegistry,
    defs: &[ToolDefinition],
    name: &str,
) -> String {
    let _ = registry;
    let tool = definition(defs, name).executor.clone().unwrap();
    tool.invoke(json!({}))
        .await
        .expect_err("the tool reports an error result")
        .to_string()
}
