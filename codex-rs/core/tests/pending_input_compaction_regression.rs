#![allow(clippy::expect_used)]

//! Pending-input regression specs around mid-turn auto compaction.
//!
//! This is intentionally a standalone integration test file so the tests can be
//! introduced without editing the aggregated `tests/suite/mod.rs`.
//!
//! The invariant is source-based: explicit active-turn steering is different
//! from ambient mailbox/context injection. Some ambient context is serialized as
//! `role: "user"`, so role alone must not be used as a proxy for user intent.

use std::sync::Arc;

use codex_core::CodexThread;
use codex_protocol::AgentPath;
use codex_protocol::models::ContentItem;
use codex_protocol::models::ResponseItem;
use codex_protocol::protocol::EventMsg;
use codex_protocol::protocol::InterAgentCommunication;
use codex_protocol::protocol::Op;
use codex_protocol::user_input::UserInput;
use core_test_support::responses;
use core_test_support::responses::ev_assistant_message;
use core_test_support::responses::ev_completed_with_tokens;
use core_test_support::responses::ev_function_call;
use core_test_support::streaming_sse::StreamingSseChunk;
use core_test_support::streaming_sse::StreamingSseServer;
use core_test_support::streaming_sse::start_streaming_sse_server;
use core_test_support::test_codex::test_codex;
use core_test_support::wait_for_event;
use pretty_assertions::assert_eq;
use serde_json::Value;
use tokio::sync::oneshot;

const FIRST_PROMPT: &str = "first prompt";
const ACTIVE_STEER_PROMPT: &str = "active steer prompt";
const QUEUED_MAIL: &str = "queued child update";
const INJECTED_USER_CONTEXT: &str = "injected user-role context";
const CALL_ID: &str = "call-mid-turn-compact";

// Streaming SSE lets tests add pending input after the first /responses request
// is in flight but before it completes. That is the race window where stale
// pending-input ordering can leak into the next request.
fn chunk(event: Value) -> StreamingSseChunk {
    StreamingSseChunk {
        gate: None,
        body: responses::sse(vec![event]),
    }
}

fn gated_chunk(gate: oneshot::Receiver<()>, events: Vec<Value>) -> StreamingSseChunk {
    StreamingSseChunk {
        gate: Some(gate),
        body: responses::sse(events),
    }
}

fn response_text(body: &[u8]) -> String {
    let value: Value = serde_json::from_slice(body).expect("parse /responses request body");
    value.to_string()
}

// Deliberately extracts every text-bearing role=user message. This includes
// both real prompts and injected user-role context, matching the ambiguity the
// production fix must not resolve by looking only at `role`.
fn user_message_texts(body: &[u8]) -> Vec<String> {
    let value: Value = serde_json::from_slice(body).expect("parse /responses request body");
    value
        .get("input")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|item| item.get("type").and_then(Value::as_str) == Some("message"))
        .filter(|item| item.get("role").and_then(Value::as_str) == Some("user"))
        .filter_map(|item| item.get("content").and_then(Value::as_array))
        .flatten()
        .filter(|content| content.get("type").and_then(Value::as_str) == Some("input_text"))
        .filter_map(|content| content.get("text").and_then(Value::as_str))
        .map(ToString::to_string)
        .collect()
}

fn has_user_message_text(body: &[u8], text: &str) -> bool {
    user_message_texts(body)
        .iter()
        .any(|candidate| candidate == text)
}

async fn build_codex(server: &StreamingSseServer) -> Arc<CodexThread> {
    test_codex()
        .with_model("gpt-5.4")
        .with_config(|config| {
            config.model_provider.name = "OpenAI (test)".to_string();
            config.model_provider.supports_websockets = false;
            config.model_auto_compact_token_limit = Some(200);
        })
        .build_with_streaming_server(server)
        .await
        .expect("build streaming Codex test session")
        .codex
}

async fn submit_user_input(codex: &CodexThread, text: &str) {
    codex
        .submit(Op::UserInput {
            environments: None,
            items: vec![UserInput::Text {
                text: text.to_string(),
                text_elements: Vec::new(),
            }],
            final_output_json_schema: None,
            responsesapi_client_metadata: None,
        })
        .await
        .expect("submit user input");
}

async fn steer_user_input(codex: &CodexThread, text: &str) {
    codex
        .steer_input(
            vec![UserInput::Text {
                text: text.to_string(),
                text_elements: Vec::new(),
            }],
            /*expected_turn_id*/ None,
            /*responsesapi_client_metadata*/ None,
        )
        .await
        .unwrap_or_else(|err| panic!("steer user input: {err:?}"));
}

async fn inject_user_role_context_without_turn(codex: &CodexThread, text: &str) {
    // This is raw model-visible context, not Op::UserInput and not steer_input.
    // It is intentionally role=user to prove that role is not enough to classify
    // an item as active human steering.
    codex
        .inject_response_items(vec![ResponseItem::Message {
            id: None,
            role: "user".to_string(),
            content: vec![ContentItem::InputText {
                text: text.to_string(),
            }],
            phase: None,
        }])
        .await
        .expect("inject user-role context without turn");
}

async fn submit_queue_only_agent_mail(codex: &CodexThread, text: &str) {
    // trigger_turn=false represents ambient child-agent mail: useful context for
    // a future model request, but not permission to preempt an already-required
    // same-turn continuation.
    codex
        .submit(Op::InterAgentCommunication {
            communication: InterAgentCommunication::new(
                AgentPath::try_from("/root/worker").expect("worker path should parse"),
                AgentPath::root(),
                Vec::new(),
                text.to_string(),
                /*trigger_turn*/ false,
            ),
        })
        .await
        .expect("submit queue-only agent mail");
    codex
        .submit(Op::ListMcpTools)
        .await
        .expect("submit list-mcp-tools barrier");
    wait_for_event(codex, |event| {
        matches!(event, EventMsg::McpListToolsResponse(_))
    })
    .await;
}

async fn wait_for_turn_complete(codex: &CodexThread) {
    wait_for_event(codex, |event| matches!(event, EventMsg::TurnComplete(_))).await;
}

// Four-response script used by the compaction tests:
// 1. initial request emits a tool call and reports tokens above the compact limit;
// 2. inline auto-compact summarizes the current turn history;
// 3. post-compact continuation resumes the interrupted model/tool work;
// 4. pending-input follow-up is available if the implementation asks for it.
fn mid_turn_compaction_streams(
    gate_completed_rx: oneshot::Receiver<()>,
    post_compact_message: &'static str,
) -> Vec<Vec<StreamingSseChunk>> {
    vec![
        vec![
            chunk(ev_function_call(CALL_ID, "test_tool", "{}")),
            gated_chunk(
                gate_completed_rx,
                vec![ev_completed_with_tokens(
                    "resp-1", /*total_tokens*/ 500,
                )],
            ),
        ],
        vec![
            chunk(ev_assistant_message("msg-compact", "AUTO_COMPACT_SUMMARY")),
            chunk(ev_completed_with_tokens(
                "resp-compact",
                /*total_tokens*/ 50,
            )),
        ],
        vec![
            chunk(ev_assistant_message(
                "msg-post-compact",
                post_compact_message,
            )),
            chunk(ev_completed_with_tokens(
                "resp-post-compact",
                /*total_tokens*/ 60,
            )),
        ],
        vec![
            chunk(ev_assistant_message(
                "msg-pending",
                "processed pending input",
            )),
            chunk(ev_completed_with_tokens(
                "resp-pending",
                /*total_tokens*/ 70,
            )),
        ],
    ]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn injected_user_role_context_does_not_force_same_turn_follow_up() {
    // Regression guard for the tempting but wrong heuristic `role == "user"`.
    // If role alone meant active steering, this injected context would force a
    // second request in the active turn after the in-flight answer completes.
    let (gate_completed_tx, gate_completed_rx) = oneshot::channel();
    let first_chunks = vec![
        chunk(ev_assistant_message("msg-1", "done")),
        gated_chunk(
            gate_completed_rx,
            vec![ev_completed_with_tokens("resp-1", /*total_tokens*/ 10)],
        ),
    ];
    let (server, _completions) = start_streaming_sse_server(vec![first_chunks]).await;
    let codex = build_codex(&server).await;

    submit_user_input(&codex, FIRST_PROMPT).await;
    server.wait_for_request_count(1).await;

    inject_user_role_context_without_turn(&codex, INJECTED_USER_CONTEXT).await;
    let _ = gate_completed_tx.send(());

    wait_for_turn_complete(&codex).await;

    let requests = server.requests().await;
    assert_eq!(
        requests.len(),
        1,
        "a raw role=user context item is not active steering and must not force a same-turn follow-up"
    );
    assert!(
        has_user_message_text(&requests[0], FIRST_PROMPT),
        "first request should include the submitted user prompt"
    );
    assert!(
        !has_user_message_text(&requests[0], INJECTED_USER_CONTEXT),
        "the injected context was added after the in-flight request was built"
    );

    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn queued_mail_is_not_promoted_ahead_of_post_compact_continuation() {
    // Mailbox context is ambient. After compaction, the model still owes the
    // continuation caused by the tool call; queued mail must not be promoted
    // into the compaction request or ahead of that continuation.
    let (gate_completed_tx, gate_completed_rx) = oneshot::channel();
    let (server, _completions) = start_streaming_sse_server(mid_turn_compaction_streams(
        gate_completed_rx,
        "resumed after compact",
    ))
    .await;
    let codex = build_codex(&server).await;

    submit_user_input(&codex, FIRST_PROMPT).await;
    server.wait_for_request_count(1).await;

    submit_queue_only_agent_mail(&codex, QUEUED_MAIL).await;
    let _ = gate_completed_tx.send(());

    wait_for_turn_complete(&codex).await;

    let requests = server.requests().await;
    assert_eq!(
        requests.len(),
        3,
        "expected initial request, compact request, and post-compact continuation"
    );

    assert!(
        has_user_message_text(&requests[0], FIRST_PROMPT),
        "first request should include the initial user prompt"
    );
    let compact_request = response_text(&requests[1]);
    assert!(
        compact_request.contains("test_tool"),
        "second request should be the compaction request over the tool-call context"
    );
    assert!(
        !compact_request.contains(QUEUED_MAIL),
        "queued mailbox context must not be included in the compaction request"
    );
    let continuation_request = response_text(&requests[2]);
    assert!(
        !continuation_request.contains(QUEUED_MAIL),
        "queued mailbox context must not be promoted ahead of model/tool continuation"
    );

    server.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "documents desired behavior: explicit active-turn steering should survive compaction and be sampled with the first post-compact continuation"]
async fn active_steer_is_sampled_with_first_post_compact_continuation() {
    // Desired behavior, ignored until the production fix exists. This is the
    // positive counterpart to the ambient-context guards: explicit active-turn
    // steering should survive compaction and join the first post-compact
    // continuation, rather than being delayed to a later extra request.
    let (gate_completed_tx, gate_completed_rx) = oneshot::channel();
    let (server, _completions) = start_streaming_sse_server(mid_turn_compaction_streams(
        gate_completed_rx,
        "resumed and handled active steer",
    ))
    .await;
    let codex = build_codex(&server).await;

    submit_user_input(&codex, FIRST_PROMPT).await;
    server.wait_for_request_count(1).await;

    steer_user_input(&codex, ACTIVE_STEER_PROMPT).await;
    let _ = gate_completed_tx.send(());

    wait_for_turn_complete(&codex).await;

    let requests = server.requests().await;
    assert_eq!(
        requests.len(),
        3,
        "active steering should be folded into the post-compact continuation instead of forcing a later request"
    );
    assert!(
        has_user_message_text(&requests[2], ACTIVE_STEER_PROMPT),
        "first post-compact continuation should include explicit active-turn steering"
    );

    server.shutdown().await;
}
