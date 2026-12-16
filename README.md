# agent-framework-rs

Build AI agents and multi-agent workflows in Rust. This independent port of the
[Microsoft Agent Framework](https://github.com/microsoft/agent-framework) gives
Rust applications an async runtime for model calls, tool use, and orchestration.

![Copper workflow paths split across three parallel executors and rejoin at one output. A blue checkpoint sits on the middle path.](docs/assets/readme-banner.webp)

## What you can build

- **A support assistant** that looks up orders with your Rust functions or
  Model Context Protocol (MCP) tools and asks for approval before making changes.
- **A document review workflow** that runs specialist agents in parallel,
  combines their findings, and pauses for a person to review the result.
- **An agent service** that streams responses over HTTP. Connect to providers
  such as OpenAI, Azure OpenAI, and Anthropic, or run models locally through Ollama.
- **A coding-agent router** that hands repair work to Codex, Claude Code,
  Copilot or Gemini over the Agent Client Protocol on the subscriptions you
  already have, checks each patch independently, and learns which model suits
  which task.

## Quick start

Use Rust 1.88 or newer. This example uses OpenAI, which is enabled by default.

```sh
cargo new hello-agent
cd hello-agent
cargo add agent-framework@0.18
cargo add tokio@1 --features macros,rt-multi-thread
```

Replace `src/main.rs` with a model client, an agent, and one request:

```rust
use agent_framework::prelude::*;

#[tokio::main]
async fn main() -> Result<()> {
    let client = OpenAIChatCompletionClient::from_env("gpt-4o-mini")?;
    let agent = Agent::builder(client)
        .name("assistant")
        .instructions("You explain technical concepts in plain language.")
        .build();

    let response = agent.run_once("What is a workflow? Give one example.").await?;
    println!("{}", response.text());
    Ok(())
}
```

Set `OPENAI_API_KEY` in your environment and run `cargo run` to print the agent's
reply.

## Examples

From a checkout of this repository, try the workflow shown in the banner. It
runs three Rust functions in parallel and combines their outputs. It needs no
API key or model server.

```sh
cargo run -p agent-framework-examples --example fan_out_fan_in
```

- [Add a tool](examples/agents/tools.rs) or [require approval for a tool call](examples/agents/approvals.rs).
- [Save and resume a workflow](examples/workflows/checkpoint_resume_fanin.rs).
- [Route coding tasks to signed-in agents over ACP](examples/coding/acp_coding_router.rs), offline.
- [Browse all examples](examples/README.md) to find model providers, orchestration patterns, hosting, and storage.

## Reference

- [Rust API docs](https://docs.rs/agent-framework) and [Cargo features](https://docs.rs/crate/agent-framework/latest/features)
- [Stable and experimental APIs](docs/feature-stages.md)
- [Upstream compatibility](docs/parity/README.md) and [project scope](SCOPE.md)
- [Release notes](CHANGELOG.md)

## Development

Run `cargo test` from the repository root. Use `cargo fmt --check` and
`cargo clippy --all-targets` before submitting changes.

## License

[MIT](LICENSE). This is an independent port and is not affiliated with or
endorsed by Microsoft.
