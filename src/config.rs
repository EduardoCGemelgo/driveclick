use std::env;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct Config {
    pub api_key: Option<String>,
    pub system1_api_key: Option<String>,
    pub model: String,
    pub whisper_url: String,
    pub whisper_model: String,
    pub whisper_lang: String,
    pub api_url: String,
    pub llm_url: String,
    pub llm_model: String,
    pub llm_api_key: Option<String>,
    pub goal_done_threshold: f64,
    pub target_present_low: f64,
    pub risk_threshold: f64,
    pub price_per_mtok_input: f64,
    pub log_dir: PathBuf,
}

impl Config {
    pub fn load() -> Self {
        let mut root_dir: Option<PathBuf> = None;

        if Path::new(".env").exists() {
            load_dotenv_if_present(Path::new(".env"));
            root_dir = env::current_dir().ok();
        } else if Path::new("Cargo.toml").exists() || Path::new("runtime").exists() {
            root_dir = env::current_dir().ok();
        }

        if let Ok(exe) = env::current_exe() {
            if let Some(found) = find_project_root(&exe) {
                load_dotenv_if_present(&found.join(".env"));
                if root_dir.is_none() {
                    root_dir = Some(found);
                }
            }
        }

        let api_key = env_non_empty(&["TYPESAFE_API_KEY"]);
        let system1_api_key = env_non_empty(&["DRIVECLICK_SYSTEM1_API_KEY", "TYPESAFE_API_KEY"]);
        let api_url = env_non_empty(&["DRIVECLICK_SYSTEM1_URL"])
            .unwrap_or_else(|| "https://api.typesafe.ai/v1/systemone".to_string());
        let model = env_non_empty(&["DRIVECLICK_MODEL", "SKYDIVE_MODEL"])
            .unwrap_or_else(|| "jev-1.16.0".to_string());
        let whisper_url = env_non_empty(&["DRIVECLICK_WHISPER_URL"])
            .unwrap_or_else(|| "http://127.0.0.1:11436/inference".to_string());
        // Native whisper.cpp GGML model (fits cleanly alongside Qwen 3B on a 4 GB laptop GPU).
        let whisper_model = env_non_empty(&["DRIVECLICK_WHISPER_MODEL", "SKYDIVE_WHISPER_MODEL"])
            .unwrap_or_else(|| "ggml-small-q5_1.bin".to_string());
        let whisper_lang = env_non_empty(&["DRIVECLICK_WHISPER_LANG"])
            .unwrap_or_else(|| "auto".to_string());
        let llm_url = env_non_empty(&["DRIVECLICK_LLM_URL"])
            .unwrap_or_else(|| "http://127.0.0.1:11435/v1/chat/completions".to_string());
        let llm_model =
            env_non_empty(&["DRIVECLICK_LLM_MODEL"]).unwrap_or_else(|| "qwen2.5:3b".to_string());
        let llm_api_key = env_non_empty(&["DRIVECLICK_LLM_API_KEY"]);

        let log_dir = root_dir
            .map(|d| d.join("logs"))
            .unwrap_or_else(|| PathBuf::from("logs"));

        Self {
            api_key,
            system1_api_key,
            model,
            whisper_url,
            whisper_model,
            whisper_lang,
            api_url,
            llm_url,
            llm_model,
            llm_api_key,
            goal_done_threshold: 0.70,
            target_present_low: 0.30,
            risk_threshold: 0.50,
            price_per_mtok_input: 0.042,
            log_dir,
        }
    }

    pub fn is_remote_backend(&self) -> bool {
        let lower = self.llm_url.to_lowercase();
        !lower.contains("127.0.0.1") && !lower.contains("localhost") && !lower.contains("[::1]")
    }

    pub fn is_custom_system1(&self) -> bool {
        !self.api_url.to_lowercase().contains("typesafe.ai")
    }
}

fn env_non_empty(keys: &[&str]) -> Option<String> {
    for k in keys {
        if let Ok(v) = env::var(k) {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

/// Walks up to 4 ancestor directories from the executable path looking for `.env`, `Cargo.toml`, or `runtime`.
pub fn find_project_root(exe_path: &Path) -> Option<PathBuf> {
    for dir in exe_path.ancestors().skip(1).take(4) {
        if dir.join(".env").exists() || dir.join("Cargo.toml").exists() || dir.join("runtime").exists() {
            return Some(dir.to_path_buf());
        }
    }
    None
}

fn load_dotenv_if_present(path: &Path) {
    let Ok(content) = fs::read_to_string(path) else {
        return;
    };
    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        if key.is_empty() || env::var_os(key).is_some() {
            continue;
        }
        let val = v.trim().trim_matches('"').trim_matches('\'');
        env::set_var(key, val);
    }
}

#[cfg(test)]
mod tests {
    use super::find_project_root;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn test_find_project_root_from_target_release() {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let base = std::env::temp_dir().join(format!("driveclick_cfg_test_{ts}"));
        let nested = base.join("target").join("release");
        fs::create_dir_all(&nested).unwrap();
        fs::write(base.join(".env"), "TYPESAFE_API_KEY=test\n").unwrap();

        let fake_exe = nested.join("DriveClick.exe");
        assert_eq!(find_project_root(&fake_exe), Some(base.clone()));

        let _ = fs::remove_dir_all(&base);
    }
}
