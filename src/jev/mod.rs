pub mod questions;

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use reqwest::blocking::{multipart, Client};
use reqwest::header::{HeaderMap, HeaderValue, AUTHORIZATION};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::config::Config;

#[derive(Debug, Clone, Serialize)]
pub struct SystemOneRequest {
    pub model: String,
    pub state: Value,
    pub questions: HashMap<String, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub assets: Option<HashMap<String, AssetSpec>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AssetSpec {
    #[serde(rename = "type")]
    pub asset_type: String,
    pub part: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SystemOneResponse {
    pub model: String,
    pub answers: HashMap<String, Answer>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Answer {
    Noul {
        noul: f64,
    },
    Choice {
        choice: String,
        confidence: f64,
        probabilities: HashMap<String, f64>,
    },
    Score {
        score: f64,
        confidence: f64,
        probabilities: HashMap<String, f64>,
    },
    Box {
        #[serde(rename = "box")]
        coords: BoxCoords,
        confidence: Option<f64>,
    },
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
pub struct BoxCoords {
    pub top: f64,
    pub bottom: f64,
    pub left: f64,
    pub right: f64,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

#[derive(Debug, Clone)]
pub struct JevCallResult {
    pub response: SystemOneResponse,
    pub latency_ms: u128,
    pub est_usd: f64,
}

pub struct JevClient {
    http: Client,
    api_url: String,
    api_key: String,
    pub model: String,
    price_per_mtok_input: f64,
    log_path: PathBuf,
    pub total_input_tokens: u64,
    pub total_usd: f64,
}

impl JevClient {
    pub fn new(cfg: &Config) -> Result<Self> {
        let api_key = cfg.system1_api_key.clone().unwrap_or_default();
        if api_key.is_empty() && !cfg.is_custom_system1() {
            bail!("TYPESAFE_API_KEY não configurada. Defina a variável de ambiente, crie .env em D:\\Claude projetos\\driveclick\\.env ou aponte DRIVECLICK_SYSTEM1_URL para seu servidor local.");
        }

        let mut headers = HeaderMap::new();
        if !api_key.is_empty() {
            let bearer = HeaderValue::from_str(&format!("Bearer {api_key}"))
                .context("API key do Sistema 1 contém caracteres inválidos")?;
            headers.insert(AUTHORIZATION, bearer);
        }

        let http = Client::builder()
            .default_headers(headers)
            .timeout(Duration::from_secs(30))
            .build()
            .context("Falha ao criar cliente HTTP")?;

        let log_path = init_log_file(&cfg.log_dir)?;

        Ok(Self {
            http,
            api_url: cfg.api_url.clone(),
            api_key,
            model: cfg.model.clone(),
            price_per_mtok_input: cfg.price_per_mtok_input,
            log_path,
            total_input_tokens: 0,
            total_usd: 0.0,
        })
    }

    #[allow(dead_code)]
    pub fn api_key_len(&self) -> usize {
        self.api_key.len()
    }

    pub fn call(
        &mut self,
        req: &SystemOneRequest,
        jpeg_frame: Option<&[u8]>,
        goal_hint: &str,
    ) -> Result<JevCallResult> {
        let has_image = jpeg_frame.is_some() || req.assets.is_some();
        let mut last_err = String::new();

        for attempt in 0..3 {
            let t0 = Instant::now();
            let builder = if let Some(img_bytes) = jpeg_frame {
                let json_body = serde_json::to_string(req)?;
                let form = multipart::Form::new()
                    .part(
                        "request",
                        multipart::Part::text(json_body).mime_str("application/json")?,
                    )
                    .part(
                        "screen_img",
                        multipart::Part::bytes(img_bytes.to_vec())
                            .file_name("screen.jpg")
                            .mime_str("image/jpeg")?,
                    );
                self.http
                    .post(&self.api_url)
                    .header("TypeSafe-Danger-Zone-Images", "true")
                    .multipart(form)
            } else {
                let mut r = self.http.post(&self.api_url).json(req);
                if has_image {
                    r = r.header("TypeSafe-Danger-Zone-Images", "true");
                }
                r
            };

            match builder.send() {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        let parsed: SystemOneResponse = resp
                            .json()
                            .context("Resposta inválida da API TypeSafe")?;
                        let latency_ms = t0.elapsed().as_millis();
                        let est_usd = (parsed.usage.input_tokens as f64 / 1_000_000.0)
                            * self.price_per_mtok_input;
                        self.total_input_tokens += parsed.usage.input_tokens;
                        self.total_usd += est_usd;

                        self.append_log(goal_hint, has_image, latency_ms, est_usd, req, &parsed);
                        return Ok(JevCallResult {
                            response: parsed,
                            latency_ms,
                            est_usd,
                        });
                    }

                    let retry_after = resp
                        .headers()
                        .get("retry-after")
                        .and_then(|h| h.to_str().ok())
                        .and_then(|s| s.parse::<u64>().ok());
                    let body = resp.text().unwrap_or_default();
                    last_err = format!("HTTP {status}: {body}");

                    if (status.as_u16() == 429 || status.is_server_error()) && attempt < 2 {
                        let wait = retry_after.unwrap_or(1 << attempt).min(10);
                        thread::sleep(Duration::from_secs(wait));
                        continue;
                    }
                    bail!("{last_err}");
                }
                Err(e) => {
                    last_err = e.to_string();
                    if attempt < 2 {
                        thread::sleep(Duration::from_secs(1 << attempt));
                        continue;
                    }
                }
            }
        }

        bail!("Falha ao chamar TypeSafe Jev: {last_err}")
    }

    fn append_log(
        &self,
        goal: &str,
        visual: bool,
        latency_ms: u128,
        est_usd: f64,
        req: &SystemOneRequest,
        resp: &SystemOneResponse,
    ) {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let q_names: Vec<&String> = req.questions.keys().collect();
        let entry = serde_json::json!({
            "ts": ts,
            "goal": goal,
            "visual": visual,
            "model": resp.model,
            "latency_ms": latency_ms,
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
            "est_usd": est_usd,
            "questions": q_names,
            "answers": resp.answers,
        });
        if let Ok(mut file) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.log_path)
        {
            let _ = writeln!(file, "{entry}");
        }
    }
}

fn init_log_file(dir: &Path) -> Result<PathBuf> {
    fs::create_dir_all(dir)?;
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    Ok(dir.join(format!("session-{ts}.jsonl")))
}
