use codex_core::CodexThread;
use codex_protocol::protocol::Op;
use codex_protocol::user_input::UserInput;
use core_test_support::responses;
use core_test_support::responses::ev_completed_with_tokens;
use core_test_support::responses::ev_function_call;
use core_test_support::responses::ev_message_item_added;
use core_test_support::responses::ev_output_text_delta;
use core_test_support::responses::ev_response_created;
use core_test_support::streaming_sse::StreamingSseChunk;
use core_test_support::streaming_sse::start_streaming_sse_server;
use core_test_support::test_codex::test_codex;
use serde_json::Value;
use serde_json::from_slice;

const OLD_PROMPT: &str = "OLD_TASK_SENTINEL";
const NEW_PROMPT: &str = "NEW_TASK_SENTINEL";
const STALE_SUMMARY: &str = "CURRENT_TASK=OLD_TASK_SENTINEL";

fn chunk(event: Value) -> StreamingSseChunk {
    StreamingSseChunk {
        gate: None,
        body: responses::sse(vec![event]),
    }
}

fn assistant_message_done_event(id: &str, text: &str) -> Value {
    serde_json::json!({
        "type": "response.output_item.done",
        "item": {
            "type": "message",
            "role": "assistant",
            "id": id,
            "content": [{"type": "output_text", "text": text}]
        }
    })
}

fn message_input_texts(body: &Value, role: &str) -> Vec<String> {
    body.get("input")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|item| item.get("type").and_then(Value::as_str) == Some("message"))
        .filter(|item| item.get("role").and_then(Value::as_str) == Some(role))
        .filter_map(|item| item.get("content").and_then(Value::as_array))
        .flatten()
        .filter(|span| span.get("type").and_then(Value::as_str) == Some("input_text"))
        .filter_map(|span| span.get("text").and_then(Value::as_str).map(str::to_owned))
        .collect()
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
        .unwrap_or_else(|err| panic!("submit user input: {err}"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn latest_steered_prompt_should_be_sampled_immediately_after_mid_turn_compact() {
    // Characterization test for the stale-active-prompt path.
    //
    // The important boundary is the first `/responses` request after mid-turn
    // auto-compaction. That request should contain the latest steered user
    // prompt as the last model-visible user message. The current runtime keeps
    // the prompt queued and resumes the older tool task first.
    //
    // Request order in this fixture:
    // 0. old task asks for a tool and reports enough token usage to compact
    // 1. auto-compaction summarizes that old task as current
    // 2. first post-compaction model request, where NEW_PROMPT should appear
    let first_chunks = vec![
        chunk(ev_response_created("resp-1")),
        chunk(ev_function_call("call-1", "test_tool", "{}")),
        chunk(ev_completed_with_tokens(
            "resp-1", /*total_tokens*/ 500,
        )),
    ];

    let compact_chunks = vec![
        chunk(ev_response_created("resp-compact")),
        chunk(assistant_message_done_event("msg-compact", STALE_SUMMARY)),
        chunk(ev_completed_with_tokens(
            "resp-compact",
            /*total_tokens*/ 50,
        )),
    ];

    // This old-task-shaped response is what the user can see before the latest
    // prompt is sampled. The test itself asserts earlier, on the request body.
    let post_compact_chunks = vec![
        chunk(ev_response_created("resp-post-compact")),
        chunk(ev_message_item_added("msg-post-compact", "")),
        chunk(ev_output_text_delta("resumed old task")),
        chunk(assistant_message_done_event(
            "msg-post-compact",
            "resumed old task",
        )),
        chunk(ev_completed_with_tokens(
            "resp-post-compact",
            /*total_tokens*/ 60,
        )),
    ];

    let steered_chunks = vec![
        chunk(ev_response_created("resp-steered")),
        chunk(assistant_message_done_event(
            "msg-steered",
            "processed latest prompt",
        )),
        chunk(ev_completed_with_tokens(
            "resp-steered",
            /*total_tokens*/ 70,
        )),
    ];

    // The fourth stream lets the current buggy path keep running if it reaches
    // the delayed steered prompt before the assertion task observes request #2.
    let (server, _completions) = start_streaming_sse_server(vec![
        first_chunks,
        compact_chunks,
        post_compact_chunks,
        steered_chunks,
    ])
    .await;

    let codex = test_codex()
        .with_model("gpt-5.4")
        .with_config(|config| {
            config.model_provider.name = "OpenAI (test)".to_string();
            config.model_provider.supports_websockets = false;
            config.model_auto_compact_token_limit = Some(200);
        })
        .build_with_streaming_server(&server)
        .await
        .unwrap_or_else(|err| panic!("build streaming Codex test session: {err}"))
        .codex;

    submit_user_input(&codex, OLD_PROMPT).await;
    // Submitted while the old turn is still active, so this becomes pending
    // steered input for that turn.
    submit_user_input(&codex, NEW_PROMPT).await;

    server.wait_for_request_count(3).await;

    let requests = server.requests().await;
    assert!(
        requests.len() >= 3,
        "expected initial, compact, and post-compact model requests; got {}",
        requests.len()
    );
    // Request #2 is the first model input after compaction. This is the earliest
    // boundary where the latest user prompt can be proven stale.
    let post_compact_body: Value =
        from_slice(&requests[2]).unwrap_or_else(|err| panic!("parse post-compact request: {err}"));
    let post_compact_user_texts = message_input_texts(&post_compact_body, "user");

    assert!(
        post_compact_user_texts
            .iter()
            .any(|text| text.contains(STALE_SUMMARY)),
        "post-compact request should preserve the stale compaction summary so the ordering hazard is visible"
    );
    assert!(
        post_compact_user_texts
            .iter()
            .any(|text| text == NEW_PROMPT),
        "BUG: latest user prompt was still pending and was not model-visible in the first request after compaction.\nuser texts: {post_compact_user_texts:#?}"
    );
    assert_eq!(
        post_compact_user_texts.last().map(String::as_str),
        Some(NEW_PROMPT),
        "latest prompt should be the last model-visible user message after compaction"
    );

    server.shutdown().await;
}
