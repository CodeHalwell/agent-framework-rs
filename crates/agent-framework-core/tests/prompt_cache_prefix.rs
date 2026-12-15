//! A named agent's tool loop resends its assistant messages exactly as
//! history replays them on the next turn, so a provider's prompt-cache
//! prefix survives the turn boundary (.NET #10674).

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

fn agent(script: &Script, name: Option<&str>) -> Agent {
    let lookup = FunctionTool::new(
        "lookup",
        "Look something up.",
        json!({"type": "object", "properties": {}}),
        |_| async move { Ok(json!("found")) },
    )
    .into_definition();
    let mut builder = Agent::builder(script.clone()).tool(lookup);
    if let Some(name) = name {
        builder = builder.name(name);
    }
    builder.build()
}

/// What Chat Completions serializes per message, for the prefix comparison:
/// a tool-role message carries no `name`, so its author name (stamped only
/// when the run ends, as upstream does) is not part of the prefix.
fn wire(messages: &[Message]) -> Vec<(String, Option<String>, String)> {
    messages
        .iter()
        .map(|m| {
            (
                m.role.to_string(),
                (m.role != Role::tool())
                    .then(|| m.author_name.clone())
                    .flatten(),
                format!("{:?}", m.contents),
            )
        })
        .collect()
}

async fn two_turns(name: Option<&str>, streaming: bool) -> Vec<Vec<Message>> {
    let script = Script::default();
    script
        .replies
        .lock()
        .unwrap()
        .extend([ask("c1"), ChatResponse::from_text("the answer")]);
    let agent = agent(&script, name);
    let history = InMemoryHistoryProvider::new();
    let mut session = AgentSession::new();
    session.context_providers.push(Arc::new(history.clone()));
    for turn in ["research this", "thanks"] {
        if streaming {
            let mut stream = agent
                .run_stream(vec![Message::user(turn)], Some(session.clone()), None)
                .await
                .unwrap();
            while let Some(update) = stream.next().await {
                update.unwrap();
            }
        } else {
            agent
                .run(vec![Message::user(turn)], Some(&mut session))
                .await
                .unwrap();
        }
    }
    let requests = script.requests.lock().unwrap().clone();
    assert_eq!(requests.len(), 3, "two loop calls, then the second turn");
    requests
}

#[tokio::test]
async fn the_loop_resends_the_named_assistant_message_history_replays() {
    for streaming in [false, true] {
        let requests = two_turns(Some("worker"), streaming).await;
        let in_loop = &requests[1];
        // The tool-call message the loop sent back already carries the name.
        let call = in_loop
            .iter()
            .find(|m| m.role == Role::assistant())
            .expect("the assistant tool-call message");
        assert_eq!(
            call.author_name.as_deref(),
            Some("worker"),
            "streaming={streaming}"
        );
        // And the next turn's request starts with exactly that request.
        let next_turn = &requests[2];
        assert!(next_turn.len() > in_loop.len());
        assert_eq!(
            wire(&next_turn[..in_loop.len()]),
            wire(in_loop),
            "streaming={streaming}: the cached prefix diverges"
        );
    }
}

#[tokio::test]
async fn an_unnamed_agent_leaves_author_names_unset() {
    let requests = two_turns(None, false).await;
    assert!(requests.iter().flatten().all(|m| m.author_name.is_none()));
    assert_eq!(wire(&requests[2][..requests[1].len()]), wire(&requests[1]));
}

#[tokio::test]
async fn an_existing_author_name_is_kept() {
    let script = Script::default();
    let mut reply = ChatResponse::from_text("hi");
    reply.messages[0].author_name = Some("upstream".into());
    script.replies.lock().unwrap().push_back(reply);
    let response = agent(&script, Some("worker"))
        .run(vec![Message::user("hello")], None)
        .await
        .unwrap();
    assert_eq!(
        response.messages[0].author_name.as_deref(),
        Some("upstream")
    );
}

/// Streams fixed updates, for author-continuity checks.
struct Chunks(Vec<ChatResponseUpdate>);

#[async_trait]
impl ChatClient for Chunks {
    async fn get_response(&self, _: Vec<Message>, _: ChatOptions) -> Result<ChatResponse> {
        Ok(ChatResponse::from_updates(self.0.clone()))
    }

    async fn get_streaming_response(&self, _: Vec<Message>, _: ChatOptions) -> Result<ChatStream> {
        Ok(futures::stream::iter(self.0.clone().into_iter().map(Ok)).boxed())
    }
}

fn chunk(text: &str, author: Option<&str>, message_id: Option<&str>) -> ChatResponseUpdate {
    ChatResponseUpdate {
        contents: vec![Content::text(text)],
        role: Some(Role::assistant()),
        author_name: author.map(str::to_string),
        message_id: message_id.map(str::to_string),
        ..Default::default()
    }
}

async fn streamed_history(updates: Vec<ChatResponseUpdate>) -> Vec<Message> {
    let agent = Agent::builder(Chunks(updates)).name("worker").build();
    let history = InMemoryHistoryProvider::new();
    let mut session = AgentSession::new();
    session.context_providers.push(Arc::new(history.clone()));
    let mut stream = agent
        .run_stream(vec![Message::user("go")], Some(session), None)
        .await
        .unwrap();
    while let Some(update) = stream.next().await {
        update.unwrap();
    }
    drop(stream);
    history
        .list_messages()
        .into_iter()
        .filter(|m| m.role == Role::assistant())
        .collect()
}

/// A stream that names its author only on the opening chunk keeps that
/// author for the rest of the message, with or without a shared message id.
#[tokio::test]
async fn a_streamed_author_carries_over_unnamed_chunks() {
    for id in [None, Some("m1")] {
        let replies = streamed_history(vec![
            chunk("one", Some("writer"), id),
            chunk(" two", None, id),
            chunk(" three", None, id),
        ])
        .await;
        assert_eq!(replies.len(), 1, "id={id:?}: {replies:?}");
        assert_eq!(replies[0].text(), "one two three");
        assert_eq!(
            replies[0].author_name.as_deref(),
            Some("writer"),
            "id={id:?}"
        );
    }
}

/// A new message id starts a new author: the next message without its own
/// name falls back to the agent's.
#[tokio::test]
async fn a_new_message_does_not_inherit_the_previous_author() {
    let replies = streamed_history(vec![
        chunk("one", Some("writer"), Some("m1")),
        chunk("two", None, Some("m2")),
    ])
    .await;
    assert_eq!(replies.len(), 2, "{replies:?}");
    assert_eq!(replies[0].author_name.as_deref(), Some("writer"));
    assert_eq!(replies[1].author_name.as_deref(), Some("worker"));
}

/// An id or role arriving after an opening chunk that had none is the same
/// message, not a new one.
#[tokio::test]
async fn a_late_message_id_keeps_the_author() {
    let mut opening = chunk("one", Some("writer"), None);
    opening.role = None;
    let replies = streamed_history(vec![opening, chunk(" two", None, Some("m1"))]).await;
    assert_eq!(replies.len(), 1, "{replies:?}");
    assert_eq!(replies[0].author_name.as_deref(), Some("writer"));
}
