use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct CompactElement {
    pub key: String,
    pub role: String,
    pub name: String,
    pub pos: [i32; 2],
    #[serde(default)]
    pub focused: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodeStep {
    pub step: usize,
    pub window_title: String,
    pub process: String,
    pub elements_count: usize,
    pub visual: bool,
    pub latency_ms: u128,
    pub action: String,
    pub used_system2: bool,
    pub screen_changed: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub elements: Vec<CompactElement>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub history: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action_detail: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub risk_score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub think_score: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goal_done_score: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodeRecord {
    pub episode_id: String,
    pub ts: u64,
    pub goal: String,
    pub effective_goal: String,
    pub outcome: String,
    pub steps: Vec<EpisodeStep>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeedbackRecord {
    pub episode_id: String,
    pub score: i8,
    pub ts: u64,
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn new_episode_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("ep-{nanos}")
}

pub fn append_episode(log_dir: &Path, rec: &EpisodeRecord) -> Result<()> {
    fs::create_dir_all(log_dir)?;
    let path = log_dir.join("episodes.jsonl");
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(file, "{}", serde_json::to_string(rec)?)?;
    Ok(())
}

pub fn append_feedback(log_dir: &Path, episode_id: &str, score: i8) -> Result<()> {
    fs::create_dir_all(log_dir)?;
    let path = log_dir.join("feedback.jsonl");
    let rec = FeedbackRecord {
        episode_id: episode_id.to_string(),
        score: score.clamp(-1, 1),
        ts: now_unix_secs(),
    };
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(file, "{}", serde_json::to_string(&rec)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        append_episode, append_feedback, CompactElement, EpisodeRecord, EpisodeStep, FeedbackRecord,
    };
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn test_episode_and_feedback_append_roundtrip() {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("driveclick_ep_test_{ts}"));
        let rec = EpisodeRecord {
            episode_id: "ep-1".into(),
            ts: 100,
            goal: "abra o Brave".into(),
            effective_goal: "abra o Brave".into(),
            outcome: "done".into(),
            steps: vec![EpisodeStep {
                step: 1,
                window_title: "Desktop".into(),
                process: "explorer.exe".into(),
                elements_count: 20,
                visual: false,
                latency_ms: 210,
                action: "click Brave".into(),
                used_system2: false,
                screen_changed: true,
                elements: vec![CompactElement {
                    key: "tb_01_brave".into(),
                    role: "taskbar_button".into(),
                    name: "Brave".into(),
                    pos: [50, 98],
                    focused: false,
                }],
                history: vec!["win".into()],
                action_detail: Some("click [taskbar_button] Brave".into()),
                risk_score: Some(0.01),
                think_score: Some(0.02),
                goal_done_score: Some(0.0),
            }],
        };

        append_episode(&dir, &rec).unwrap();
        append_feedback(&dir, "ep-1", 1).unwrap();

        let ep_line = fs::read_to_string(dir.join("episodes.jsonl")).unwrap();
        let ep_back: EpisodeRecord = serde_json::from_str(ep_line.trim()).unwrap();
        assert_eq!(ep_back.episode_id, "ep-1");
        assert_eq!(ep_back.steps.len(), 1);
        assert_eq!(ep_back.steps[0].elements.len(), 1);
        assert_eq!(ep_back.steps[0].elements[0].pos, [50, 98]);
        assert_eq!(
            ep_back.steps[0].action_detail.as_deref(),
            Some("click [taskbar_button] Brave")
        );
        assert_eq!(ep_back.steps[0].risk_score, Some(0.01));

        // Ensure legacy episode JSON without new optional fields still deserializes cleanly.
        let legacy = r#"{"episode_id":"ep-old","ts":1,"goal":"g","effective_goal":"g","outcome":"done","steps":[{"step":1,"window_title":"W","process":"p.exe","elements_count":1,"visual":false,"latency_ms":10,"action":"ok","used_system2":false,"screen_changed":false}]}"#;
        let legacy_back: EpisodeRecord = serde_json::from_str(legacy).unwrap();
        assert!(legacy_back.steps[0].elements.is_empty());
        assert!(legacy_back.steps[0].history.is_empty());
        assert!(legacy_back.steps[0].action_detail.is_none());
        assert!(legacy_back.steps[0].risk_score.is_none());

        let fb_line = fs::read_to_string(dir.join("feedback.jsonl")).unwrap();
        let fb_back: FeedbackRecord = serde_json::from_str(fb_line.trim()).unwrap();
        assert_eq!(fb_back.episode_id, "ep-1");
        assert_eq!(fb_back.score, 1);

        let _ = fs::remove_dir_all(&dir);
    }
}
