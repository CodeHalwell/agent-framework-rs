//! Talk to a remote Agent2Agent (A2A) server as if it were a local agent:
//! `A2AAgent` implements the `SupportsAgentRun` trait over the A2A JSON-RPC protocol,
//! and reusing one `AgentSession` carries the remote `contextId`/`taskId`
//! across turns for a real multi-turn conversation.
//!
//! Point it at any A2A-compliant server -- for instance the one from the
//! `hosting_server` example (`--features hosting`, nested A2A router), or a
//! public sample server:
//! ```bash
//! A2A_AGENT_URL=http://127.0.0.1:8080/a2a \
//! cargo run -p agent-framework-examples --example a2a_client
//! ```

use agent_framework::a2a::A2AClient;
use agent_framework::prelude::*;

#[tokio::main]
async fn main() -> Result<()> {
    let Ok(url) = std::env::var("A2A_AGENT_URL") else {
        println!("set A2A_AGENT_URL to an A2A server's endpoint to run this example");
        return Ok(());
    };

    // Agent cards may only point the client at `https` endpoints unless plain
    // `http` is opted into. Allow it only when the URL you configured is
    // itself `http` (e.g. a local server), mirroring upstream's samples.
    let client = A2AClient::from_url(&url).allow_insecure_http(url.starts_with("http://"));
    let agent = A2AAgent::from_client("remote-agent", client);

    // Optional: fetch the server's agent card (name, description, skills)
    // from its .well-known discovery document.
    match agent.initialize().await {
        Ok(card) => println!("connected to '{}': {}", card.name, card.description),
        Err(e) => println!("no agent card ({e}); proceeding with bare JSON-RPC"),
    }

    // Single-shot, stateless call.
    let response = agent.run_once("Hello! What can you do?").await?;
    println!("agent: {}", response.text());

    // Multi-turn: reuse a session so the remote contextId/taskId are replayed
    // on the next call and the server sees one continuous conversation.
    let mut session = agent.create_session();
    agent
        .run(vec![Message::user("My name is Ada.")], Some(&mut session))
        .await?;
    let reply = agent
        .run(vec![Message::user("What is my name?")], Some(&mut session))
        .await?;
    println!("agent (same conversation): {}", reply.text());

    Ok(())
}
