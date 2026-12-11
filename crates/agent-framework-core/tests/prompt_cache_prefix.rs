//! A named agent's tool loop resends its own replies with the agent's name,
//! the same way the history replays them on the next turn, so a provider's
//! automatic prompt-cache prefix stays reusable (upstream .NET #10674).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use agent_framework_core::client::{ChatClient, ChatStream};
use agent_framework_core::error::Result;
use agent_framework_core::history::InMemoryHistoryProvider;
use agent_framework_core::prelude::*;
use agent_framework_core::tools::FunctionTool;
use agent_framework_core::types::FunctionArguments;
use async_trait::async_trait;
use futures::StreamExt;
use serde_json::json;

/// Plays a script of replies and records every request it receives.
#[derive(Clone, Default)]
struct Script {
    replies: Arc<Mutex<VecDeque<ChatResponse>>>,
    requests: Arc<Mutex<Vec<Vec<Message>>>>,
}

impl Script {
    fn new(replies: Vec<ChatResponse>) -> Self {
        Self {
            replies: Arc::new(Mutex::new(replies.into())),
            requests: Arc::default(),
        }
    }

    fn requests(&self) -> Vec<Vec<Message>> {
        self.requests.lock().unwrap().clone()
    }
}

#[async_trait]
impl ChatClient for Script {
    async fn get_response(
        &self,
        messages: Vec<Message>,
        _options: ChatOptions,
    ) -> Result<ChatResponse> {
        self.requests.lock().unwrap().push(messages);
        Ok(self
            .replies
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or_else(|| ChatResponse::from_text("done")))
    }

    async fn get_streaming_response(
        &self,
        messages: Vec<Message>,
        options: ChatOptions,
    ) -> Result<ChatStream> {
        let response = self.get_response(messages, options).await?;
        let update = ChatResponseUpdate {
            contents: response.messages[0].contents.clone(),
            role: Some(Role::assistant()),
            author_name: response.messages[0].author_name.clone(),
            ..Default::default()
        };
        Ok(futures::stream::iter(vec![Ok(update)]).boxed())
    }
}

fn ask(call_id: &str) -> ChatResponse {
    ChatResponse {
        messages: vec![Message::with_contents(
            Role::assistant(),
            vec![Content::FunctionCall(FunctionCallContent::new(
                call_id,
                "lookup",
                Some(FunctionArguments::Raw("{}".into())),
            ))],
        )],
        ..Default::default()
    }
}

fn agent(client: &Script, name: Option<&str>) -> Agent {
    let lookup = FunctionTool::new(
        "lookup",
        "Look something up.",
        json!({"type": "object", "properties": {}}),
        |_| async move { Ok(json!("found")) },
    )
    .into_definition();
    let mut builder = Agent::builder(client.clone()).tool(lookup);
    if let Some(name) = name {
        builder = builder.name(name);
    }
    builder.build()
}

fn assistant_names(request: &[Message]) -> Vec<Option<String>> {
    request
        .iter()
        .filter(|m| m.role == Role::assistant())
        .map(|m| m.author_name.clone())
        .collect()
}

#[tokio::test]
async fn the_tool_loop_resends_replies_with_the_agent_name() {
    for streaming in [false, true] {
        let client = Script::new(vec![ask("c1"), ChatResponse::from_text("first answer")]);
        let agent = agent(&client, Some("worker"));
        // An explicit history provider, shared by `Arc` with the clone the
        // streaming run takes by value.
        let mut session = AgentSession::new();
        session
            .context_providers
            .push(Arc::new(InMemoryHistoryProvider::new()));

        if streaming {
            let mut stream = agent
                .run_stream(vec![Message::user("turn 1")], Some(session.clone()), None)
                .await
                .unwrap();
            while let Some(update) = stream.next().await {
                update.unwrap();
            }
        } else {
            agent
                .run(vec![Message::user("turn 1")], Some(&mut session))
                .await
                .unwrap();
        }
        agent
            .run(vec![Message::user("turn 2")], Some(&mut session))
            .await
            .unwrap();

        let requests = client.requests();
        assert_eq!(requests.len(), 3, "streaming={streaming}");
        // Within turn 1, the loop resent the tool-call message already named.
        assert_eq!(
            assistant_names(&requests[1]),
            [Some("worker".to_string())],
            "streaming={streaming}"
        );
        // Turn 2 replays the history: the same tool-call message, named the
        // same, so turn 1's second request is a prefix of turn 2's request.
        // Names are compared on assistant messages only: providers send no
        // `name` on tool results (OpenAI's `tool` role has no such field), and
        // those the loop creates itself keep the end-of-run stamp, as upstream.
        let in_loop = &requests[1];
        let replayed = &requests[2][..in_loop.len()];
        for (a, b) in in_loop.iter().zip(replayed) {
            assert_eq!(a.role, b.role, "streaming={streaming}");
            assert_eq!(a.text(), b.text(), "streaming={streaming}");
            if a.role == Role::assistant() {
                assert_eq!(a.author_name, b.author_name, "streaming={streaming}");
            }
        }
    }
}

#[tokio::test]
async fn an_existing_author_name_is_kept_and_unnamed_agents_add_none() {
    let mut named_reply = ask("c1");
    named_reply.messages[0].author_name = Some("specialist".into());
    let client = Script::new(vec![named_reply, ChatResponse::from_text("ok")]);
    agent(&client, Some("worker"))
        .run(vec![Message::user("q")], None)
        .await
        .unwrap();
    assert_eq!(
        assistant_names(&client.requests()[1]),
        [Some("specialist".to_string())]
    );

    let client = Script::new(vec![ask("c1"), ChatResponse::from_text("ok")]);
    agent(&client, None)
        .run(vec![Message::user("q")], None)
        .await
        .unwrap();
    assert_eq!(assistant_names(&client.requests()[1]), [None]);
}
