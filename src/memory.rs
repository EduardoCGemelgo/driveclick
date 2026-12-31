use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::observe::{PixelRect, UiElement, WindowSnapshot};

const SKILLS_FILE: &str = "skills_memory.jsonl";
const MAX_FAILURES_BEFORE_INVALIDATE: u32 = 2;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RecordedStep {
    ClickName {
        role: String,
        name: String,
    },
    DoubleClickName {
        role: String,
        name: String,
    },
    RightClickName {
        role: String,
        name: String,
    },
    PressKey {
        key: String,
    },
    Scroll {
        delta: i32,
    },
    CircleCursor,
    TypeLiteral {
        role: String,
        name: String,
        text: String,
        submit: bool,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProceduralSkill {
    pub id: String,
    pub goal_norm: String,
    pub goal_example: String,
    pub process: String,
    pub steps: Vec<RecordedStep>,
    pub hits: u32,
    pub failures: u32,
    pub last_used_ts: u64,
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn normalize_goal_key(goal: &str) -> String {
    let trimmed = goal
        .trim()
        .trim_end_matches(|c: char| matches!(c, '.' | '!' | '?' | ',' | ';' | ':'))
        .to_lowercase();
    trimmed.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn is_global_skill(steps: &[RecordedStep]) -> bool {
    !steps.is_empty()
        && steps.iter().all(|s| match s {
            RecordedStep::PressKey { .. }
            | RecordedStep::Scroll { .. }
            | RecordedStep::CircleCursor => true,
            RecordedStep::ClickName { role, .. }
            | RecordedStep::DoubleClickName { role, .. }
            | RecordedStep::RightClickName { role, .. } => role == "taskbar_button",
            RecordedStep::TypeLiteral { .. } => false,
        })
}

fn load_map(log_dir: &Path) -> BTreeMap<(String, String), ProceduralSkill> {
    let mut map = BTreeMap::new();
    let path = log_dir.join(SKILLS_FILE);
    let Ok(content) = fs::read_to_string(&path) else {
        return map;
    };
    for line in content.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Ok(skill) = serde_json::from_str::<ProceduralSkill>(t) {
            map.insert((skill.goal_norm.clone(), skill.process.clone()), skill);
        }
    }
    map
}

fn save_map(log_dir: &Path, map: &BTreeMap<(String, String), ProceduralSkill>) -> Result<()> {
    fs::create_dir_all(log_dir)?;
    let path = log_dir.join(SKILLS_FILE);
    let tmp = log_dir.join(format!("{SKILLS_FILE}.tmp"));
    let mut buf = String::new();
    for skill in map.values() {
        buf.push_str(&serde_json::to_string(skill)?);
        buf.push('\n');
    }
    fs::write(&tmp, buf)?;
    fs::rename(&tmp, &path)?;
    Ok(())
}

pub fn find_matching_skill(log_dir: &Path, goal: &str, process: &str) -> Option<ProceduralSkill> {
    let g = normalize_goal_key(goal);
    if g.is_empty() {
        return None;
    }
    let map = load_map(log_dir);
    let exact = map.get(&(g.clone(), process.to_lowercase()));
    if let Some(sk) = exact {
        if sk.failures < MAX_FAILURES_BEFORE_INVALIDATE && !sk.steps.is_empty() {
            return Some(sk.clone());
        }
    }
    if let Some(sk) = map.get(&(g, "*".to_string())) {
        if sk.failures < MAX_FAILURES_BEFORE_INVALIDATE
            && !sk.steps.is_empty()
            && is_global_skill(&sk.steps)
        {
            return Some(sk.clone());
        }
    }
    None
}

pub fn record_success(
    log_dir: &Path,
    goal: &str,
    process: &str,
    steps: Vec<RecordedStep>,
) -> Result<()> {
    let g = normalize_goal_key(goal);
    if g.is_empty() || steps.is_empty() {
        return Ok(());
    }
    let proc_key = if is_global_skill(&steps) {
        "*".to_string()
    } else {
        process.to_lowercase()
    };
    let mut map = load_map(log_dir);
    let key = (g.clone(), proc_key.clone());
    let now = now_unix_secs();
    if let Some(existing) = map.get_mut(&key) {
        existing.steps = steps;
        existing.hits = existing.hits.saturating_add(1);
        existing.failures = 0;
        existing.last_used_ts = now;
        existing.goal_example = goal.to_string();
    } else {
        let id = format!("sk-{}", now);
        map.insert(
            key,
            ProceduralSkill {
                id,
                goal_norm: g,
                goal_example: goal.to_string(),
                process: proc_key,
                steps,
                hits: 1,
                failures: 0,
                last_used_ts: now,
            },
        );
    }
    save_map(log_dir, &map)
}

pub fn record_hit(log_dir: &Path, skill: &ProceduralSkill) -> Result<()> {
    let mut map = load_map(log_dir);
    let key = (skill.goal_norm.clone(), skill.process.clone());
    if let Some(existing) = map.get_mut(&key) {
        existing.hits = existing.hits.saturating_add(1);
        existing.failures = 0;
        existing.last_used_ts = now_unix_secs();
        return save_map(log_dir, &map);
    }
    Ok(())
}

pub fn record_failure(log_dir: &Path, goal: &str, process: &str) -> Result<()> {
    let g = normalize_goal_key(goal);
    if g.is_empty() {
        return Ok(());
    }
    let mut map = load_map(log_dir);
    let mut changed = false;
    for candidate in [process.to_lowercase(), "*".to_string()] {
        if let Some(existing) = map.get_mut(&(g.clone(), candidate)) {
            existing.failures = existing.failures.saturating_add(1);
            existing.last_used_ts = now_unix_secs();
            changed = true;
            break;
        }
    }
    if changed {
        save_map(log_dir, &map)?;
    }
    Ok(())
}

pub fn list_skills(log_dir: &Path) -> Vec<ProceduralSkill> {
    let mut v: Vec<ProceduralSkill> = load_map(log_dir).into_values().collect();
    v.sort_by(|a, b| b.hits.cmp(&a.hits).then_with(|| b.last_used_ts.cmp(&a.last_used_ts)));
    v
}

pub fn clear_skills(log_dir: &Path) -> Result<()> {
    let path = log_dir.join(SKILLS_FILE);
    if path.exists() {
        fs::remove_file(path)?;
    }
    Ok(())
}

/// Finds a matching element in the current snapshot by exact `(role, name)` (case-insensitive).
pub fn resolve_element<'a>(
    snapshot: &'a WindowSnapshot,
    role: &str,
    name: &str,
) -> Option<&'a UiElement> {
    let nr = role.trim().to_lowercase();
    let nn = name.trim().to_lowercase();
    snapshot
        .elements
        .iter()
        .find(|e| e.role.to_lowercase() == nr && e.name.trim().to_lowercase() == nn)
}

/// Checks whether a skill's first step (and all named steps) are resolvable on the current screen.
pub fn skill_first_rect(snapshot: &WindowSnapshot, skill: &ProceduralSkill) -> Option<PixelRect> {
    match skill.steps.first()? {
        RecordedStep::ClickName { role, name }
        | RecordedStep::DoubleClickName { role, name }
        | RecordedStep::RightClickName { role, name }
        | RecordedStep::TypeLiteral { role, name, .. } => {
            resolve_element(snapshot, role, name).map(|e| e.rect)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        clear_skills, find_matching_skill, list_skills, normalize_goal_key, record_failure,
        record_hit, record_success, RecordedStep,
    };
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn test_memory_roundtrip_hit_and_invalidation() {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("driveclick_mem_test_{ts}"));

        assert_eq!(normalize_goal_key("  Abra a Nova Aba!  "), "abra a nova aba");

        // Global shortcut skill
        record_success(
            &dir,
            "Abra uma nova aba!",
            "brave.exe",
            vec![RecordedStep::PressKey {
                key: "ctrl_t".into(),
            }],
        )
        .unwrap();
        let sk = find_matching_skill(&dir, "abra uma nova aba", "chrome.exe")
            .expect("global skill should match across processes");
        assert_eq!(sk.process, "*");
        assert_eq!(sk.hits, 1);

        record_hit(&dir, &sk).unwrap();
        assert_eq!(list_skills(&dir)[0].hits, 2);

        // App-scoped click skill invalidated after 2 failures
        record_success(
            &dir,
            "clique em Salvar",
            "Notepad.exe",
            vec![RecordedStep::ClickName {
                role: "button".into(),
                name: "Salvar".into(),
            }],
        )
        .unwrap();
        assert!(find_matching_skill(&dir, "clique em salvar", "notepad.exe").is_some());
        assert!(find_matching_skill(&dir, "clique em salvar", "brave.exe").is_none());

        record_failure(&dir, "clique em salvar", "notepad.exe").unwrap();
        assert!(find_matching_skill(&dir, "clique em salvar", "notepad.exe").is_some());
        record_failure(&dir, "clique em salvar", "notepad.exe").unwrap();
        assert!(find_matching_skill(&dir, "clique em salvar", "notepad.exe").is_none());

        clear_skills(&dir).unwrap();
        assert!(list_skills(&dir).is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
