//! The NDJSON contract: one message in, one reply out. See CLAUDE.md for the format.

use heapless::String;
use serde::{Deserialize, Serialize};

pub const MAX_LINE: usize = 4096;
type TaskId = String<64>;

#[derive(Deserialize)]
struct Message {
    task_id: TaskId,
    event: Event,
    budget: Option<Budget>,
    checkpoint_id: Option<u32>,
    // `payload` is the host's business: it is accepted and ignored
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Event {
    Start,
    Step,
    Finish,
}

#[derive(Deserialize)]
struct Budget {
    max_steps: u32,
    timeout_ms: u64,
}

#[derive(Serialize)]
pub struct Reply {
    #[serde(skip_serializing_if = "Option::is_none")]
    task_id: Option<TaskId>,
    event: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    checkpoint_id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    elapsed_ms: Option<u64>,
}

impl Reply {
    pub fn error(task_id: Option<TaskId>, reason: &'static str) -> Self {
        Reply {
            task_id,
            event: "error",
            reason: Some(reason),
            checkpoint_id: None,
            elapsed_ms: None,
        }
    }
}

struct Task {
    id: TaskId,
    budget: Budget,
    checkpoint_id: u32,
    started_ms: u64,
}

impl Task {
    fn reply(&self, event: &'static str, reason: Option<&'static str>, now_ms: u64) -> Reply {
        Reply {
            task_id: Some(self.id.clone()),
            event,
            reason,
            checkpoint_id: Some(self.checkpoint_id),
            elapsed_ms: Some(now_ms - self.started_ms),
        }
    }
}

// shortcut: one task at a time, make this a table when the host needs to run tasks in parallel
#[derive(Default)]
pub struct Kernel {
    task: Option<Task>,
}

impl Kernel {
    pub fn handle(&mut self, line: &[u8], now_ms: u64) -> Reply {
        let mut unescaped = [0; MAX_LINE];
        let Ok((msg, _)) = serde_json_core::from_slice_escaped::<Message>(line, &mut unescaped)
        else {
            return Reply::error(None, "bad_message");
        };

        if let Event::Start = msg.event {
            if self.task.is_some() {
                return Reply::error(Some(msg.task_id), "busy");
            }
            let Some(budget) = msg.budget else {
                return Reply::error(Some(msg.task_id), "no_budget");
            };
            let task = self.task.insert(Task {
                id: msg.task_id,
                budget,
                checkpoint_id: msg.checkpoint_id.unwrap_or(0),
                started_ms: now_ms,
            });
            return task.reply("started", None, now_ms);
        }

        let Some(task) = self.task.as_mut().filter(|task| task.id == msg.task_id) else {
            return Reply::error(Some(msg.task_id), "unknown_task");
        };
        let reply = match msg.event {
            Event::Step if task.checkpoint_id < task.budget.max_steps => {
                task.checkpoint_id += 1;
                return task.reply("checkpoint", None, now_ms);
            }
            Event::Step => task.reply("stopped", Some("max_steps"), now_ms),
            _ => task.reply("finished", None, now_ms),
        };
        self.task = None;
        reply
    }

    pub fn stop_if_timed_out(&mut self, now_ms: u64) -> Option<Reply> {
        let task = self
            .task
            .take_if(|task| now_ms - task.started_ms >= task.budget.timeout_ms)?;
        Some(task.reply("stopped", Some("timeout"), now_ms))
    }
}
