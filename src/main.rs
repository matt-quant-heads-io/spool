mod protocol;
use protocol::{Bus, Policy, Send};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::HashMap, env, fs::File, sync::Arc, time::Duration};
use tokio::{
    io::{self, AsyncBufReadExt, AsyncWriteExt, BufReader},
    sync::{Semaphore, mpsc},
};

#[derive(Deserialize)]
struct Request {
    id: u64,
    agent: String,
    #[serde(flatten)]
    op: Operation,
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
enum Operation {
    Spawn,
    SendMessage { body: Send },
    ReadInbox { after_id: usize },
    ReadMessageBoards { board: String, after_id: usize },
    Chat { body: Value },
}

#[derive(Deserialize)]
struct Config {
    agents: Vec<String>,
    policy: Policy,
    // Only the trusted host supplies endpoints, once at startup.
    model_routes: Option<HashMap<String, String>>,
}

struct Replica {
    url: String,
    slots: Semaphore,
    client: reqwest::Client,
}

impl Replica {
    async fn chat(&self, body: Value) -> Result<Value, String> {
        let _permit = self.slots.acquire().await.map_err(|e| e.to_string())?;
        let mut request = self.client.post(&self.url).json(&body);
        if let Ok(key) = env::var("VLLM_API_KEY") {
            request = request.bearer_auth(key);
        }
        let resp = request
            .send()
            .await
            .map_err(|e| e.to_string())?
            .error_for_status()
            .map_err(|e| e.to_string())?;
        let data: Value = resp.json().await.map_err(|e| e.to_string())?;
        let finish = data.pointer("/choices/0/finish_reason");
        let content = data.pointer("/choices/0/message/content");
        if finish.and_then(Value::as_str) != Some("length")
            && !content.is_some_and(Value::is_string)
        {
            return Err("missing model response".into());
        }
        Ok(json!({"content": content, "usage": data.get("usage"), "finish_reason": finish}))
    }
}

fn reply(id: u64, result: Result<Value, String>) -> String {
    let response = match result {
        Ok(value) => json!({"id":id, "result":value}),
        Err(error) => json!({"id":id, "error":error}),
    };
    response.to_string() + "\n"
}

// A private, newline-framed pipe per run. Only the Python host has the handles.
// Model requests run concurrently, while all deliveries are serialized here.
#[tokio::main(worker_threads = 2)]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = env::args()
        .nth(1)
        .ok_or("missing path to a new message log")?;
    let mut lines = BufReader::new(io::stdin()).lines();
    let config: Config = serde_json::from_str(&lines.next_line().await?.ok_or("missing config")?)?;
    let mut bus = Bus::new(config.agents, config.policy, File::create_new(path)?)?;
    let cap: usize = env::var("SPOOL_IN_FLIGHT")
        .unwrap_or_else(|_| "2".into())
        .parse()?;
    if cap == 0 {
        return Err("SPOOL_IN_FLIGHT must be positive".into());
    }
    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(420))
        .redirect(reqwest::redirect::Policy::none())
        .build()?;
    let mut endpoints = HashMap::new();
    let mut routes = HashMap::new();
    let legacy = config.model_routes.is_none();
    let pools = match config.model_routes {
        Some(routes) => routes,
        None => HashMap::from([(String::new(), env::var("VLLM_BASE_URL")?)]),
    };
    for (model, bases) in pools {
        let mut replicas = Vec::new();
        for base in bases.split(',') {
            let base = base.trim().trim_end_matches('/');
            if base.is_empty() {
                return Err("empty inference endpoint".into());
            }
            let replica = endpoints.entry(base.to_owned()).or_insert_with(|| {
                Arc::new(Replica {
                    url: format!("{base}/chat/completions"),
                    slots: Semaphore::new(cap),
                    client: http.clone(),
                })
            });
            replicas.push(replica.clone());
        }
        routes.insert(model, replicas);
    }
    let (tx, mut rx) = mpsc::channel::<String>(128);
    let output = tokio::spawn(async move {
        let mut out = io::stdout();
        // Drain only replies already waiting. There is no timer or extra wait
        // for an isolated call, and a busy pipe needs fewer blocking writes.
        let mut batch = Vec::with_capacity(128);
        let mut bytes = Vec::with_capacity(32 * 1024);
        while rx.recv_many(&mut batch, 128).await > 0 {
            bytes.clear();
            for line in batch.drain(..) {
                bytes.extend_from_slice(line.as_bytes());
            }
            out.write_all(&bytes).await?;
            out.flush().await?;
        }
        Ok::<(), io::Error>(())
    });
    tx.send(reply(0, Ok(json!("ready")))).await?;
    while let Some(line) = lines.next_line().await? {
        let Request { id, agent, op } = serde_json::from_str(&line)?;
        let result = match op {
            Operation::Spawn => bus.spawn(&agent).map(|child| json!(child)),
            Operation::SendMessage { body } => bus.send(&agent, body).map(|v| json!(v)),
            Operation::ReadInbox { after_id } => bus.read(&agent, None, after_id).map(|v| json!(v)),
            Operation::ReadMessageBoards { board, after_id } => {
                bus.read(&agent, Some(&board), after_id).map(|v| json!(v))
            }
            Operation::Chat { body } => {
                let model = body.get("model").and_then(Value::as_str);
                let selected = if legacy { Some("") } else { model };
                let pool = selected.and_then(|name| routes.get(name));
                match bus.inference_index(&agent, model) {
                    Err(e) => Err(e),
                    Ok(index) => {
                        let Some(replicas) = pool else {
                            tx.send(reply(id, Err("no inference route for model".into())))
                                .await?;
                            continue;
                        };
                        // Stable assignment keeps the entire turn on the same replica.
                        let replica = replicas[index % replicas.len()].clone();
                        let output = tx.clone();
                        tokio::spawn(async move {
                            let result = replica
                                .chat(body)
                                .await
                                .map_err(|e| format!("inference failed: {e}"));
                            let _ = output.send(reply(id, result)).await;
                        });
                        continue;
                    }
                }
            }
        };
        tx.send(reply(id, result)).await?;
    }
    drop(tx);
    output.await??;
    Ok(())
}
