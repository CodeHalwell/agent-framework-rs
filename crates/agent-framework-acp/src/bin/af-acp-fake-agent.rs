//! `af-acp-fake-agent`: a deterministic, credential-free ACP agent for host
//! integration tests. See [`agent_framework_acp::fake_agent`] for its
//! scenarios.

fn main() {
    std::process::exit(agent_framework_acp::fake_agent::run(
        std::env::args().skip(1),
    ));
}
