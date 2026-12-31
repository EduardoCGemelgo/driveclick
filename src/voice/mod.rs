use std::net::{TcpStream, ToSocketAddrs};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::SampleFormat;
use reqwest::blocking::{multipart, Client};
use serde::Deserialize;

use crate::config::find_project_root;

mod sherpa;

pub const TARGET_SAMPLE_RATE: u32 = 16_000;
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const SILENCE_RMS_GATE: f32 = 0.005;
const HOTWORDS_MAX_CHARS: usize = 600;
const DEFAULT_WHISPER_HOTWORDS: &str = "DriveClick, Hybrid, Brave, Chrome, Edge, Firefox, Antigravity, VS Code, Visual Studio Code, Explorador de Arquivos, Bloco de Notas, Notepad, Configurações, Settings, Terminal, PowerShell, WhatsApp, GitHub, YouTube, Wikipedia, Google, Excel, Word, Spotify, Discord, Ctrl, Alt, Tab, Enter";
const CURATED_HOTWORDS: &[&str] = &[
    "Brave", "Chrome", "Edge", "Firefox", "Antigravity", "VS Code", "Visual Studio Code",
    "Cursor", "Claude", "ChatGPT", "Gemini", "GitHub", "GitLab", "Docker", "WhatsApp",
    "Telegram", "Discord", "Slack", "Teams", "Spotify", "YouTube", "Wikipedia", "Google",
    "Gmail", "Outlook", "Notion", "Obsidian", "Figma", "Canva", "Excel", "Word",
    "PowerPoint", "OneDrive", "DriveClick", "Hybrid", "PowerShell", "Terminal",
    "Bloco de Notas", "Notepad", "Explorador de Arquivos", "Configurações", "Settings",
    "Steam", "VLC", "Tailscale", "QGIS", "AutoCAD", "Revit", "Blender",
];
static INSTALLED_APPS_CACHE: OnceLock<Vec<String>> = OnceLock::new();
static CHUNK_SEQ: AtomicU64 = AtomicU64::new(1);

/// Scans Windows Start Menu `*.lnk` shortcuts once per process (depth <= 4, max 160 names)
/// to populate an automatic local hotword library of installed desktop apps.
pub fn discover_installed_app_names() -> Vec<String> {
    INSTALLED_APPS_CACHE
        .get_or_init(|| {
            let mut roots = Vec::new();
            if let Ok(pd) = std::env::var("ProgramData") {
                roots.push(PathBuf::from(pd).join(r"Microsoft\Windows\Start Menu\Programs"));
            }
            if let Ok(ad) = std::env::var("APPDATA") {
                roots.push(PathBuf::from(ad).join(r"Microsoft\Windows\Start Menu\Programs"));
            }
            let noise = [
                "uninstall",
                "desinstalar",
                "readme",
                "help",
                "ajuda",
                "manual",
                "website",
                "license",
                "changelog",
            ];
            let mut seen = std::collections::HashSet::new();
            let mut out = Vec::new();

            fn walk_dir(
                dir: &Path,
                depth: usize,
                noise: &[&str],
                seen: &mut std::collections::HashSet<String>,
                out: &mut Vec<String>,
            ) {
                if depth > 4 || out.len() >= 160 {
                    return;
                }
                let Ok(entries) = std::fs::read_dir(dir) else {
                    return;
                };
                for entry in entries.flatten() {
                    if out.len() >= 160 {
                        break;
                    }
                    let path = entry.path();
                    if path.is_dir() {
                        walk_dir(&path, depth + 1, noise, seen, out);
                    } else if path
                        .extension()
                        .and_then(|e| e.to_str())
                        .map(|e| e.eq_ignore_ascii_case("lnk"))
                        .unwrap_or(false)
                    {
                        let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                            continue;
                        };
                        let name = stem.trim();
                        let len = name.chars().count();
                        if !(2..=36).contains(&len) {
                            continue;
                        }
                        let low = name.to_lowercase();
                        if noise.iter().any(|n| low.contains(n)) {
                            continue;
                        }
                        if seen.insert(low) {
                            out.push(name.to_string());
                        }
                    }
                }
            }

            for root in roots {
                if root.is_dir() {
                    walk_dir(&root, 0, &noise, &mut seen, &mut out);
                }
            }
            out.sort_by_key(|a| a.to_lowercase());
            out
        })
        .clone()
}

/// Returns the deduplicated hotword library combining live window hints,
/// `DRIVECLICK_VOICE_HOTWORDS`, curated desktop/app terms, and installed Start Menu apps.
pub fn hotword_library(extra_terms: &[String]) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();

    let mut push = |raw: &str| {
        let trimmed = raw.trim();
        if trimmed.chars().count() < 2 {
            return;
        }
        let low = trimmed.to_lowercase();
        if seen.insert(low) {
            out.push(trimmed.to_string());
        }
    };

    for term in extra_terms {
        push(term);
    }
    if let Ok(env_terms) = std::env::var("DRIVECLICK_VOICE_HOTWORDS") {
        for term in env_terms.split(',') {
            push(term);
        }
    }
    for &term in CURATED_HOTWORDS {
        push(term);
    }
    for term in discover_installed_app_names() {
        push(&term);
    }
    out
}

/// Builds a deduplicated, length-capped hotwords prompt prioritizing live window hints,
/// default desktop/app vocabulary, and optional `DRIVECLICK_VOICE_HOTWORDS` env overrides.
pub fn build_whisper_hotwords_prompt(extra_terms: &[String]) -> String {
    let mut seen = std::collections::HashSet::new();
    let mut out: Vec<String> = Vec::new();
    let mut total_len = 0usize;

    let mut push = |raw: &str| {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return;
        }
        let low = trimmed.to_lowercase();
        if !seen.insert(low) {
            return;
        }
        let sep_len = if out.is_empty() { 0 } else { 2 };
        let add_len = sep_len + trimmed.chars().count();
        if total_len + add_len > HOTWORDS_MAX_CHARS {
            return;
        }
        total_len += add_len;
        out.push(trimmed.to_string());
    };

    for term in extra_terms {
        push(term);
    }
    for term in DEFAULT_WHISPER_HOTWORDS.split(',') {
        push(term);
    }
    if let Ok(env_terms) = std::env::var("DRIVECLICK_VOICE_HOTWORDS") {
        for term in env_terms.split(',') {
            push(term);
        }
    }
    out.join(", ")
}

#[derive(Debug, Deserialize)]
struct WhisperJsonReply {
    #[serde(default)]
    text: String,
}

enum VoiceBackend {
    Sherpa(sherpa::SherpaEngine),
    WhisperHttp {
        http: Client,
        url: String,
        lang: String,
        child_slot: Option<Arc<Mutex<Option<Child>>>>,
        local_child: Option<Child>,
    },
}

pub struct VoiceWorker {
    backend: VoiceBackend,
    pub device: String,
    pub model: String,
}

impl VoiceWorker {
    /// Connects to local native Parakeet INT8 (`sherpa-onnx-c-api.dll`, ~190ms CPU with hotwords),
    /// a running `whisper-server` (local or remote API), or starts portable `whisper-server.exe`.
    pub fn spawn(whisper_url: &str, model_name: &str, lang: &str) -> Result<Self> {
        Self::spawn_inner(whisper_url, model_name, lang, None)
    }

    /// Same as `spawn`, but stores any spawned `whisper-server.exe` child in `external_slot` so
    /// the GUI host can terminate it synchronously in `Drop`.
    pub fn spawn_with_child_slot(
        whisper_url: &str,
        model_name: &str,
        lang: &str,
        external_slot: Arc<Mutex<Option<Child>>>,
    ) -> Result<Self> {
        Self::spawn_inner(whisper_url, model_name, lang, Some(external_slot))
    }

    fn spawn_inner(
        whisper_url: &str,
        model_name: &str,
        lang: &str,
        external_slot: Option<Arc<Mutex<Option<Child>>>>,
    ) -> Result<Self> {
        let lang_norm = if lang.trim().is_empty() {
            "auto".to_string()
        } else {
            lang.trim().to_lowercase()
        };
        let (host, port) = parse_host_port(whisper_url)?;
        let is_local = matches!(host.as_str(), "127.0.0.1" | "localhost" | "::1");

        // Default to 4 threads (faster on hybrid P+E CPUs like i7-12700H than 8 threads).
        let threads = std::env::var("DRIVECLICK_WHISPER_THREADS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map(|n| n.clamp(2, 8))
            .unwrap_or(4);

        let engine = std::env::var("DRIVECLICK_ASR_ENGINE")
            .unwrap_or_else(|_| "auto".to_string())
            .trim()
            .to_lowercase();
        if engine != "whisper" && is_local {
            if let Some(dll_path) = locate_sherpa_dll() {
                let is_cjk = matches!(lang_norm.as_str(), "zh" | "ja" | "ko" | "yue");
                let is_omni = matches!(
                    lang_norm.as_str(),
                    "ar" | "hi" | "tr" | "vi" | "th" | "id" | "fa" | "ur" | "he" | "sw" | "bn" | "ta"
                );
                let target_family = match engine.as_str() {
                    "sensevoice" | "sense_voice" => "sensevoice",
                    "omnilingual" | "omni" => "omnilingual",
                    "parakeet" => "parakeet",
                    _ if is_cjk => "sensevoice",
                    _ if is_omni => "omnilingual",
                    _ => "parakeet",
                };

                let load_res: Option<Result<sherpa::SherpaEngine>> = match target_family {
                    "sensevoice" => locate_sense_voice_model_dir().map(|dir| {
                        sherpa::SherpaEngine::load_sense_voice(
                            &dll_path,
                            &dir,
                            threads as i32,
                            &lang_norm,
                        )
                    }),
                    "omnilingual" => locate_omnilingual_model_dir().map(|dir| {
                        sherpa::SherpaEngine::load_omnilingual(&dll_path, &dir, threads as i32)
                    }),
                    _ => locate_parakeet_model_dir().map(|dir| {
                        let hw_score = std::env::var("DRIVECLICK_HOTWORDS_SCORE")
                            .ok()
                            .and_then(|s| s.trim().parse::<f32>().ok())
                            .unwrap_or(5.0);
                        let base_hw = hotword_library(&[]);
                        sherpa::SherpaEngine::load_parakeet(
                            &dll_path,
                            &dir,
                            threads as i32,
                            hw_score,
                            &base_hw,
                        )
                    }),
                };

                match load_res {
                    Some(Ok(eng)) => {
                        let model_label = eng.model_label.clone();
                        return Ok(Self {
                            backend: VoiceBackend::Sherpa(eng),
                            device: "ONNX".to_string(),
                            model: model_label,
                        });
                    }
                    Some(Err(err)) => {
                        if matches!(
                            engine.as_str(),
                            "parakeet" | "sensevoice" | "sense_voice" | "omnilingual" | "omni"
                        ) {
                            return Err(err);
                        }
                        eprintln!(
                            "[VOICE] ONNX {target_family} indisponível ({err}); usando fallback whisper-server"
                        );
                    }
                    None => {
                        if matches!(
                            engine.as_str(),
                            "parakeet" | "sensevoice" | "sense_voice" | "omnilingual" | "omni"
                        ) {
                            bail!("DRIVECLICK_ASR_ENGINE={engine}, mas o modelo {target_family} não foi encontrado em runtime\\models");
                        }
                    }
                }
            } else if matches!(
                engine.as_str(),
                "parakeet" | "sensevoice" | "sense_voice" | "omnilingual" | "omni"
            ) {
                bail!("DRIVECLICK_ASR_ENGINE={engine}, mas runtime\\sherpa\\sherpa-onnx-c-api.dll não foi encontrada");
            }
        }

        let http = Client::builder()
            .timeout(Duration::from_secs(30))
            .build()
            .context("Falha ao criar cliente HTTP do Whisper")?;

        let resolved_model_label = resolve_model_path(model_name)
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().to_string()))
            .unwrap_or_else(|| model_name.to_string());

        if is_tcp_reachable(&host, port, Duration::from_millis(400)) {
            return Ok(Self {
                backend: VoiceBackend::WhisperHttp {
                    http,
                    url: whisper_url.to_string(),
                    lang: lang_norm,
                    child_slot: external_slot,
                    local_child: None,
                },
                device: if is_local { "CPP" } else { "API" }.to_string(),
                model: resolved_model_label,
            });
        }

        if !is_local {
            bail!("Servidor Whisper remoto inacessível em {host}:{port}");
        }

        let server_exe = locate_whisper_server()
            .context("whisper-server.exe não encontrado em runtime\\whisper")?;
        let model_path = resolve_model_path(model_name)
            .with_context(|| format!("Modelo GGML não encontrado para '{model_name}' em runtime\\models"))?;

        let mut child = Command::new(&server_exe)
            .arg("-m")
            .arg(&model_path)
            .args([
                "--host",
                &host,
                "--port",
                &port.to_string(),
                "-l",
                &lang_norm,
                "-t",
                &threads.to_string(),
                "-nt",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(CREATE_NO_WINDOW)
            .spawn()
            .with_context(|| format!("Falha ao iniciar {}", server_exe.display()))?;

        let mut ready = false;
        for _ in 0..80 {
            thread::sleep(Duration::from_millis(250));
            if is_tcp_reachable(&host, port, Duration::from_millis(250)) {
                ready = true;
                break;
            }
            if let Ok(Some(status)) = child.try_wait() {
                bail!("whisper-server.exe encerrou cedo ({status})");
            }
        }
        if !ready {
            let _ = child.kill();
            let _ = child.wait();
            bail!("whisper-server.exe não respondeu em {host}:{port} após 20s");
        }

        let model_label = model_path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| model_name.to_string());

        let local_child = if let Some(ref slot) = external_slot {
            if let Ok(mut guard) = slot.lock() {
                *guard = Some(child);
                None
            } else {
                Some(child)
            }
        } else {
            Some(child)
        };

        Ok(Self {
            backend: VoiceBackend::WhisperHttp {
                http,
                url: whisper_url.to_string(),
                lang: lang_norm,
                child_slot: external_slot,
                local_child,
            },
            device: "CPP".to_string(),
            model: model_label,
        })
    }

    pub fn transcribe_wav(&mut self, wav_path: &Path) -> Result<(String, u64)> {
        self.transcribe_wav_with_prompt(wav_path, &[])
    }

    pub fn transcribe_wav_with_prompt(
        &mut self,
        wav_path: &Path,
        extra_terms: &[String],
    ) -> Result<(String, u64)> {
        let t0 = Instant::now();
        let rms = wav_rms(wav_path)?;
        if rms < SILENCE_RMS_GATE {
            return Ok((String::new(), t0.elapsed().as_millis() as u64));
        }

        match &self.backend {
            VoiceBackend::Sherpa(engine) => {
                let hw_terms = hotword_library(extra_terms);
                let raw = engine.transcribe_wav(wav_path, &hw_terms)?;
                Ok((clean_whisper_transcript(&raw), t0.elapsed().as_millis() as u64))
            }
            VoiceBackend::WhisperHttp { http, url, lang, .. } => {
                let prompt = build_whisper_hotwords_prompt(extra_terms);
                let form = multipart::Form::new()
                    .file("file", wav_path)
                    .with_context(|| format!("Falha ao ler WAV {}", wav_path.display()))?
                    .text("language", lang.clone())
                    .text("prompt", prompt)
                    .text("response_format", "json")
                    .text("temperature", "0.0");

                let mut req = http.post(url).multipart(form);
                if let Ok(api_key) = std::env::var("DRIVECLICK_WHISPER_API_KEY") {
                    let trimmed = api_key.trim();
                    if !trimmed.is_empty() {
                        req = req.bearer_auth(trimmed);
                    }
                }

                let resp = req
                    .send()
                    .context("Falha ao enviar áudio para whisper-server")?;

                let status = resp.status();
                if !status.is_success() {
                    let body = resp.text().unwrap_or_default();
                    bail!("whisper-server retornou HTTP {status}: {body}");
                }

                let body = resp.text().context("Falha ao ler resposta do whisper-server")?;
                let text = match serde_json::from_str::<WhisperJsonReply>(&body) {
                    Ok(parsed) => clean_whisper_transcript(&parsed.text),
                    Err(_) => clean_whisper_transcript(&body),
                };
                Ok((text, t0.elapsed().as_millis() as u64))
            }
        }
    }
}

impl Drop for VoiceWorker {
    fn drop(&mut self) {
        if let VoiceBackend::WhisperHttp {
            child_slot,
            local_child,
            ..
        } = &mut self.backend
        {
            if let Some(mut c) = local_child.take() {
                let _ = c.kill();
                let _ = c.wait();
            } else if let Some(ref slot) = child_slot {
                if let Ok(mut guard) = slot.lock() {
                    if let Some(mut c) = guard.take() {
                        let _ = c.kill();
                        let _ = c.wait();
                    }
                }
            }
        }
    }
}

fn candidate_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = find_project_root(&exe) {
            roots.push(root);
        }
        if let Some(dir) = exe.parent() {
            roots.push(dir.to_path_buf());
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    roots
}

fn locate_sherpa_dll() -> Option<PathBuf> {
    for root in candidate_roots() {
        let cand = root.join("runtime").join("sherpa").join("sherpa-onnx-c-api.dll");
        if cand.is_file() {
            return Some(cand);
        }
        let side = root.join("sherpa-onnx-c-api.dll");
        if side.is_file() {
            return Some(side);
        }
    }
    None
}

fn locate_parakeet_model_dir() -> Option<PathBuf> {
    for root in candidate_roots() {
        let dir = root
            .join("runtime")
            .join("models")
            .join("parakeet-tdt-0.6b-v3-int8");
        if dir.join("encoder.int8.onnx").is_file()
            && dir.join("decoder.int8.onnx").is_file()
            && dir.join("joiner.int8.onnx").is_file()
            && dir.join("tokens.txt").is_file()
            && dir.join("bpe.vocab").is_file()
        {
            return Some(dir);
        }
    }
    None
}

fn locate_sense_voice_model_dir() -> Option<PathBuf> {
    for root in candidate_roots() {
        let dir = root.join("runtime").join("models").join("sense-voice-int8");
        if dir.join("model.int8.onnx").is_file() && dir.join("tokens.txt").is_file() {
            return Some(dir);
        }
    }
    None
}

fn locate_omnilingual_model_dir() -> Option<PathBuf> {
    for root in candidate_roots() {
        let dir = root
            .join("runtime")
            .join("models")
            .join("omnilingual-300m-ctc-int8");
        if dir.join("model.int8.onnx").is_file() && dir.join("tokens.txt").is_file() {
            return Some(dir);
        }
    }
    None
}

fn locate_whisper_server() -> Option<PathBuf> {
    for root in candidate_roots() {
        let base = root.join("runtime").join("whisper");
        for cand in [base.join("Release").join("whisper-server.exe"), base.join("whisper-server.exe")] {
            if cand.is_file() {
                return Some(cand);
            }
        }
        if let Ok(entries) = std::fs::read_dir(&base) {
            for entry in entries.flatten() {
                let p = entry.path().join("whisper-server.exe");
                if p.is_file() {
                    return Some(p);
                }
            }
        }
        let side = root.join("whisper-server.exe");
        if side.is_file() {
            return Some(side);
        }
    }
    None
}

fn resolve_model_path(model_name: &str) -> Option<PathBuf> {
    let trimmed = model_name.trim();
    if !trimmed.is_empty() && Path::new(trimmed).is_file() {
        return Some(PathBuf::from(trimmed));
    }

    let alias_file = match trimmed.to_lowercase().as_str() {
        "small" => Some("ggml-small-q5_1.bin"),
        "base" => Some("ggml-base-q5_1.bin"),
        "tiny" => Some("ggml-tiny-q5_1.bin"),
        "medium" => Some("ggml-medium-q5_0.bin"),
        "large-v3-turbo" => Some("ggml-large-v3-turbo-q5_0.bin"),
        _ => None,
    };

    for root in candidate_roots() {
        let models_dir = root.join("runtime").join("models");
        if !models_dir.is_dir() {
            continue;
        }
        if !trimmed.is_empty() {
            let direct = models_dir.join(trimmed);
            if direct.is_file() {
                return Some(direct);
            }
        }
        if let Some(af) = alias_file {
            let p = models_dir.join(af);
            if p.is_file() {
                return Some(p);
            }
        }
        let fallback = models_dir.join("ggml-small-q5_1.bin");
        if fallback.is_file() {
            return Some(fallback);
        }
        if let Ok(entries) = std::fs::read_dir(&models_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                    if name.starts_with("ggml-") && name.ends_with(".bin") && path.is_file() {
                        return Some(path);
                    }
                }
            }
        }
    }
    None
}

fn parse_host_port(url: &str) -> Result<(String, u16)> {
    let trimmed = url.trim();
    let (scheme, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
        ("https", r)
    } else if let Some(r) = trimmed.strip_prefix("http://") {
        ("http", r)
    } else {
        ("http", trimmed)
    };
    let authority = rest.split('/').next().unwrap_or(rest);
    if authority.is_empty() {
        bail!("URL do Whisper inválida: {url}");
    }
    if let Some((h, p)) = authority.rsplit_once(':') {
        if let Ok(port) = p.parse::<u16>() {
            return Ok((h.trim_matches(['[', ']']).to_string(), port));
        }
    }
    let default_port = if scheme == "https" { 443 } else { 80 };
    Ok((authority.trim_matches(['[', ']']).to_string(), default_port))
}

fn is_tcp_reachable(host: &str, port: u16, timeout: Duration) -> bool {
    let addr_str = format!("{host}:{port}");
    let Ok(addrs) = addr_str.to_socket_addrs() else {
        return false;
    };
    for addr in addrs {
        if TcpStream::connect_timeout(&addr, timeout).is_ok() {
            return true;
        }
    }
    false
}

/// Computes normalized RMS energy [0.0..1.0] of a PCM16 WAV file for the silence gate.
pub fn wav_rms(wav_path: &Path) -> Result<f32> {
    let mut reader = hound::WavReader::open(wav_path)
        .with_context(|| format!("Falha ao abrir WAV {}", wav_path.display()))?;
    let spec = reader.spec();
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    match spec.sample_format {
        hound::SampleFormat::Int => {
            for s in reader.samples::<i16>() {
                let v = s? as f64 / i16::MAX as f64;
                sum_sq += v * v;
                count += 1;
            }
        }
        hound::SampleFormat::Float => {
            for s in reader.samples::<f32>() {
                let v = s? as f64;
                sum_sq += v * v;
                count += 1;
            }
        }
    }
    if count == 0 {
        return Ok(0.0);
    }
    Ok((sum_sq / count as f64).sqrt() as f32)
}

/// Strips whisper.cpp non-speech markers (`[BLANK_AUDIO]`, `(música)`, `[...]`, etc.)
/// and normalizes whitespace.
pub fn clean_whisper_transcript(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut bracket_depth = 0usize;
    let mut paren_depth = 0usize;

    for ch in raw.chars() {
        match ch {
            '[' => bracket_depth += 1,
            ']' => bracket_depth = bracket_depth.saturating_sub(1),
            '(' if bracket_depth == 0 => paren_depth += 1,
            ')' if bracket_depth == 0 && paren_depth > 0 => paren_depth -= 1,
            _ if bracket_depth == 0 && paren_depth == 0 => out.push(ch),
            _ => {}
        }
    }

    let collapsed = out.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let lower = trimmed.to_lowercase();
    if matches!(
        lower.as_str(),
        "obrigado."
            | "obrigado"
            | "thank you."
            | "thank you"
            | "gracias."
            | "gracias"
            | "you"
            | "legendas pela comunidade amara.org"
            | "."
            | "..."
            | "-"
    ) {
        return String::new();
    }
    trimmed.to_string()
}

pub fn default_input_device_name() -> Option<String> {
    let host = cpal::default_host();
    host.default_input_device()?.name().ok()
}

pub struct ActiveRecording {
    _stream: cpal::Stream,
    samples: Arc<Mutex<Vec<f32>>>,
    sample_rate: u32,
    channels: usize,
}

impl ActiveRecording {
    pub fn start() -> Result<Self> {
        let samples: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::with_capacity(48_000 * 5)));
        let (stream, sample_rate, channels) = open_input_stream(Arc::clone(&samples))?;
        Ok(Self {
            _stream: stream,
            samples,
            sample_rate,
            channels,
        })
    }

    pub fn stop_and_save_wav(self, path: &Path) -> Result<usize> {
        drop(self._stream);
        let raw = self.samples.lock().map(|v| v.clone()).unwrap_or_default();
        let mut resampled =
            downmix_and_resample(&raw, self.channels, self.sample_rate, TARGET_SAMPLE_RATE);
        normalize_gain(&mut resampled);
        write_pcm16_wav(path, &resampled, TARGET_SAMPLE_RATE)?;
        Ok(resampled.len())
    }
}

/// Continuously monitors the default microphone and emits completed utterances
/// as 16 kHz mono WAV files whenever speech pauses (~750 ms) or hits 7.0 s.
pub struct ContinuousListener {
    stop_flag: Arc<AtomicBool>,
    live_level_bits: Arc<AtomicU32>,
    _worker: thread::JoinHandle<()>,
}

impl ContinuousListener {
    pub fn start(
        chunk_tx: mpsc::Sender<PathBuf>,
        live_level_bits: Arc<AtomicU32>,
    ) -> Result<Self> {
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop_flag);
        let level_bg = Arc::clone(&live_level_bits);

        let (init_tx, init_rx) = mpsc::channel::<Result<()>>();
        let handle = thread::spawn(move || {
            let incoming: Arc<Mutex<Vec<f32>>> = Arc::new(Mutex::new(Vec::with_capacity(48_000)));
            let (stream, sample_rate, channels) = match open_input_stream(Arc::clone(&incoming)) {
                Ok(v) => {
                    let _ = init_tx.send(Ok(()));
                    v
                }
                Err(e) => {
                    let _ = init_tx.send(Err(e));
                    return;
                }
            };

            let pre_roll_max = (TARGET_SAMPLE_RATE as usize * 300) / 1000;
            let min_utterance = (TARGET_SAMPLE_RATE as usize * 450) / 1000;
            let max_utterance = TARGET_SAMPLE_RATE as usize * 7;
            let silence_end = Duration::from_millis(750);
            const SPEECH_RMS_THRESHOLD: f32 = 0.008;

            let mut pre_roll: Vec<f32> = Vec::with_capacity(pre_roll_max);
            let mut utt: Vec<f32> = Vec::new();
            let mut speaking = false;
            let mut last_voice_at = Instant::now();

            while !stop_bg.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(50));
                let raw = {
                    let Ok(mut guard) = incoming.lock() else {
                        continue;
                    };
                    if guard.is_empty() {
                        continue;
                    }
                    std::mem::take(&mut *guard)
                };

                let mono = downmix_and_resample(&raw, channels, sample_rate, TARGET_SAMPLE_RATE);
                if mono.is_empty() {
                    continue;
                }

                let rms = (mono.iter().map(|s| s * s).sum::<f32>() / mono.len() as f32).sqrt();
                let meter = (rms * 5.0).clamp(0.0, 1.0);
                level_bg.store(meter.to_bits(), Ordering::Relaxed);

                if rms >= SPEECH_RMS_THRESHOLD {
                    if !speaking {
                        speaking = true;
                        utt.clear();
                        utt.extend_from_slice(&pre_roll);
                    }
                    last_voice_at = Instant::now();
                }

                if speaking {
                    utt.extend_from_slice(&mono);
                    let pause_done = last_voice_at.elapsed() >= silence_end;
                    let too_long = utt.len() >= max_utterance;
                    if pause_done || too_long {
                        if utt.len() >= min_utterance {
                            let mut to_save = std::mem::take(&mut utt);
                            normalize_gain(&mut to_save);
                            let seq = CHUNK_SEQ.fetch_add(1, Ordering::Relaxed);
                            let path =
                                std::env::temp_dir().join(format!("driveclick_chunk_{seq}.wav"));
                            if write_pcm16_wav(&path, &to_save, TARGET_SAMPLE_RATE).is_ok() {
                                let _ = chunk_tx.send(path);
                            }
                        } else {
                            utt.clear();
                        }
                        speaking = false;
                        pre_roll.clear();
                    }
                } else {
                    pre_roll.extend_from_slice(&mono);
                    if pre_roll.len() > pre_roll_max {
                        let drop_n = pre_roll.len() - pre_roll_max;
                        pre_roll.drain(0..drop_n);
                    }
                }
            }

            if speaking && utt.len() >= min_utterance {
                normalize_gain(&mut utt);
                let seq = CHUNK_SEQ.fetch_add(1, Ordering::Relaxed);
                let path = std::env::temp_dir().join(format!("driveclick_chunk_{seq}.wav"));
                if write_pcm16_wav(&path, &utt, TARGET_SAMPLE_RATE).is_ok() {
                    let _ = chunk_tx.send(path);
                }
            }

            level_bg.store(0.0f32.to_bits(), Ordering::Relaxed);
            drop(stream);
        });

        match init_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                stop_flag,
                live_level_bits,
                _worker: handle,
            }),
            Ok(Err(e)) => Err(e),
            Err(e) => bail!("Listener encerrou antes de iniciar: {e}"),
        }
    }

    pub fn stop(&self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        self.live_level_bits.store(0.0f32.to_bits(), Ordering::Relaxed);
    }
}

impl Drop for ContinuousListener {
    fn drop(&mut self) {
        self.stop();
    }
}

fn open_input_stream(samples: Arc<Mutex<Vec<f32>>>) -> Result<(cpal::Stream, u32, usize)> {
    let host = cpal::default_host();
    let device = host
        .default_input_device()
        .context("Nenhum microfone padrão encontrado")?;
    let supported = device
        .default_input_config()
        .context("Falha ao ler configuração do microfone")?;
    let sample_rate = supported.sample_rate().0;
    let channels = supported.channels() as usize;
    let fmt = supported.sample_format();
    let config = supported.config();

    let stream = match fmt {
        SampleFormat::F32 => {
            let buf = Arc::clone(&samples);
            device.build_input_stream(
                &config,
                move |data: &[f32], _| {
                    if let Ok(mut out) = buf.lock() {
                        out.extend_from_slice(data);
                    }
                },
                |e| eprintln!("Erro áudio: {e}"),
                None,
            )?
        }
        SampleFormat::I16 => {
            let buf = Arc::clone(&samples);
            device.build_input_stream(
                &config,
                move |data: &[i16], _| {
                    if let Ok(mut out) = buf.lock() {
                        out.extend(data.iter().map(|s| *s as f32 / i16::MAX as f32));
                    }
                },
                |e| eprintln!("Erro áudio: {e}"),
                None,
            )?
        }
        SampleFormat::U16 => {
            let buf = Arc::clone(&samples);
            device.build_input_stream(
                &config,
                move |data: &[u16], _| {
                    if let Ok(mut out) = buf.lock() {
                        out.extend(data.iter().map(|s| (*s as f32 - 32768.0) / 32768.0));
                    }
                },
                |e| eprintln!("Erro áudio: {e}"),
                None,
            )?
        }
        other => bail!("Formato de áudio não suportado: {other:?}"),
    };

    stream.play()?;
    Ok((stream, sample_rate, channels))
}

pub fn normalize_gain(samples: &mut [f32]) {
    let peak = samples.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    if peak >= 0.015 && peak < 0.70 {
        let gain = (0.85 / peak).min(6.0);
        for s in samples.iter_mut() {
            *s = (*s * gain).clamp(-1.0, 1.0);
        }
    }
}

pub fn downmix_and_resample(
    interleaved: &[f32],
    channels: usize,
    src_rate: u32,
    dst_rate: u32,
) -> Vec<f32> {
    if interleaved.is_empty() || channels == 0 || src_rate == 0 || dst_rate == 0 {
        return Vec::new();
    }
    let frame_count = interleaved.len() / channels;
    let mut mono = Vec::with_capacity(frame_count);
    for f in 0..frame_count {
        let mut sum = 0.0f32;
        for c in 0..channels {
            sum += interleaved[f * channels + c];
        }
        mono.push(sum / channels as f32);
    }

    if src_rate == dst_rate || mono.len() < 2 {
        return mono;
    }

    let ratio = src_rate as f64 / dst_rate as f64;
    let out_len = ((mono.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = i as f64 * ratio;
        let idx = src_pos.floor() as usize;
        if idx + 1 < mono.len() {
            let frac = (src_pos - idx as f64) as f32;
            out.push(mono[idx] * (1.0 - frac) + mono[idx + 1] * frac);
        } else {
            out.push(*mono.last().unwrap_or(&0.0));
        }
    }
    out
}

pub fn write_pcm16_wav(path: &Path, samples: &[f32], sample_rate: u32) -> Result<()> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)?;
    for s in samples {
        let clamped = (s.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
        writer.write_sample(clamped)?;
    }
    writer.finalize()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        build_whisper_hotwords_prompt, clean_whisper_transcript, hotword_library, parse_host_port,
        wav_rms, write_pcm16_wav, HOTWORDS_MAX_CHARS,
    };
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn test_clean_whisper_transcript() {
        assert_eq!(clean_whisper_transcript("[BLANK_AUDIO]"), "");
        assert_eq!(clean_whisper_transcript("  (música)  [SILÊNCIO] "), "");
        assert_eq!(
            clean_whisper_transcript(" [ruído]   abra   o Brave  (tosse) "),
            "abra o Brave"
        );
        assert_eq!(clean_whisper_transcript("Obrigado."), "");
        assert_eq!(clean_whisper_transcript("Thank you."), "");
        assert_eq!(clean_whisper_transcript("Gracias."), "");
    }

    #[test]
    fn test_wav_rms_silence_vs_tone() {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let p_sil = std::env::temp_dir().join(format!("driveclick_rms_sil_{ts}.wav"));
        let p_tone = std::env::temp_dir().join(format!("driveclick_rms_tone_{ts}.wav"));

        write_pcm16_wav(&p_sil, &vec![0.0f32; 1600], 16_000).unwrap();
        let tone: Vec<f32> = (0..1600)
            .map(|i| 0.25 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin())
            .collect();
        write_pcm16_wav(&p_tone, &tone, 16_000).unwrap();

        assert!(wav_rms(&p_sil).unwrap() < 0.001);
        assert!(wav_rms(&p_tone).unwrap() > 0.10);

        let _ = std::fs::remove_file(&p_sil);
        let _ = std::fs::remove_file(&p_tone);
    }

    #[test]
    fn test_parse_host_port() {
        assert_eq!(
            parse_host_port("http://127.0.0.1:11436/inference").unwrap(),
            ("127.0.0.1".to_string(), 11436)
        );
        assert_eq!(
            parse_host_port("https://api.exemplo.com/inference").unwrap(),
            ("api.exemplo.com".to_string(), 443)
        );
    }

    #[test]
    fn test_build_whisper_hotwords_prompt_dedup_and_cap() {
        let extras = vec![
            "brave".to_string(),
            "ANTIGRAVITY".to_string(),
            "Figma".to_string(),
            "  ".to_string(),
            "figma".to_string(),
            "Notion".to_string(),
        ];
        let prompt = build_whisper_hotwords_prompt(&extras);
        assert!(prompt.to_lowercase().contains("brave"));
        assert!(prompt.contains("Figma"));
        assert!(prompt.contains("Notion"));
        assert_eq!(prompt.to_lowercase().matches("brave").count(), 1);
        assert_eq!(prompt.to_lowercase().matches("figma").count(), 1);
        assert!(prompt.chars().count() <= HOTWORDS_MAX_CHARS);

        let long_extras: Vec<String> = (0..100).map(|i| format!("CustomApp{i:03}")).collect();
        let capped = build_whisper_hotwords_prompt(&long_extras);
        assert!(capped.chars().count() <= HOTWORDS_MAX_CHARS);
    }

    #[test]
    fn test_hotword_library_includes_curated_and_extra_dedup() {
        let extras = vec!["brave".to_string(), "MinhaAppUnica".to_string()];
        let lib = hotword_library(&extras);
        assert!(lib.iter().any(|t| t == "MinhaAppUnica"));
        assert!(lib.iter().any(|t| t.eq_ignore_ascii_case("Wikipedia")));
        assert!(lib.iter().any(|t| t.eq_ignore_ascii_case("Antigravity")));
        assert_eq!(
            lib.iter().filter(|t| t.eq_ignore_ascii_case("brave")).count(),
            1
        );
    }

    #[test]
    #[ignore]
    fn test_sherpa_parakeet_end_to_end() {
        let bench_dir = std::path::Path::new(
            r"C:\Users\Moned\.gemini\antigravity\brain\3de0acf3-223d-4beb-b8cd-95c59fc321d8\scratch\asr_bench",
        );
        let mut worker =
            super::VoiceWorker::spawn("http://127.0.0.1:11436/inference", "parakeet", "auto")
                .expect("spawn VoiceWorker with Parakeet");
        assert_eq!(worker.device, "ONNX");

        let cases = [
            ("01_brave.wav", "Brave"),
            ("02_antigravity.wav", ""),
            ("03_wiki.wav", "Wikipedia"),
            ("04_vscode.wav", "VS Code"),
            ("05_github.wav", "GitHub"),
            ("06_en_mix.wav", "DriveClick"),
        ];
        // Warmup
        let _ = worker.transcribe_wav_with_prompt(&bench_dir.join("01_brave.wav"), &[]);
        let mut total_ms = 0u64;
        for (fn_name, expect) in cases {
            let (txt, ms) = worker
                .transcribe_wav_with_prompt(&bench_dir.join(fn_name), &["Brave".to_string(), "Antigravity".to_string()])
                .expect("transcribe");
            total_ms += ms;
            println!("  {fn_name} | {ms:3}ms | {txt:?}");
            if !expect.is_empty() {
                assert!(
                    txt.to_lowercase().contains(&expect.to_lowercase()),
                    "{fn_name}: expected {expect:?} in {txt:?}"
                );
            }
        }
        let avg_ms = total_ms / cases.len() as u64;
        println!("AVG_RUST_PARAKEET={avg_ms}ms");
        assert!(avg_ms < 400, "avg_ms too slow: {avg_ms}");
    }

    #[test]
    #[ignore]
    fn test_sherpa_multilingual_all_three_engines() {
        let wav_dir = std::path::Path::new(
            r"C:\Users\Moned\.gemini\antigravity\brain\3de0acf3-223d-4beb-b8cd-95c59fc321d8\scratch\asr_100\wavs",
        );
        // 1) Parakeet (auto / pt)
        let mut w_eu =
            super::VoiceWorker::spawn("http://127.0.0.1:11436/inference", "parakeet", "auto")
                .expect("spawn Parakeet");
        assert_eq!(w_eu.device, "ONNX");
        assert_eq!(w_eu.model, "parakeet-tdt-0.6b-v3-int8");
        let _ = w_eu.transcribe_wav_with_prompt(&wav_dir.join("pt_01.wav"), &[]);
        let (pt_txt, pt_ms) = w_eu
            .transcribe_wav_with_prompt(&wav_dir.join("pt_01.wav"), &[])
            .expect("pt");
        println!("PARAKEET pt_01 | {pt_ms}ms | {pt_txt:?}");
        assert!(pt_txt.to_lowercase().contains("brave"));
        assert!(pt_ms < 400);
        drop(w_eu);

        // 2) SenseVoice (zh + ja)
        let mut w_zh =
            super::VoiceWorker::spawn("http://127.0.0.1:11436/inference", "sensevoice", "zh")
                .expect("spawn SenseVoice zh");
        assert_eq!(w_zh.device, "ONNX");
        assert_eq!(w_zh.model, "sense-voice-int8");
        let _ = w_zh.transcribe_wav_with_prompt(&wav_dir.join("zh_01.wav"), &[]);
        let (zh_txt, zh_ms) = w_zh
            .transcribe_wav_with_prompt(&wav_dir.join("zh_01.wav"), &[])
            .expect("zh");
        println!("SENSEVOICE zh_01 | {zh_ms}ms | {zh_txt:?}");
        assert!(zh_txt.to_lowercase().contains("brave"));
        assert!(zh_ms < 250);
        drop(w_zh);

        let mut w_ja =
            super::VoiceWorker::spawn("http://127.0.0.1:11436/inference", "sensevoice", "ja")
                .expect("spawn SenseVoice ja");
        assert_eq!(w_ja.device, "ONNX");
        assert_eq!(w_ja.model, "sense-voice-int8");
        let _ = w_ja.transcribe_wav_with_prompt(&wav_dir.join("ja_07.wav"), &[]);
        let (ja_txt, ja_ms) = w_ja
            .transcribe_wav_with_prompt(&wav_dir.join("ja_07.wav"), &[])
            .expect("ja");
        println!("SENSEVOICE ja_07 | {ja_ms}ms | {ja_txt:?}");
        assert!(!ja_txt.is_empty());
        assert!(ja_ms < 250);
        drop(w_ja);

        // 3) Omnilingual CTC (ar)
        let mut w_ar =
            super::VoiceWorker::spawn("http://127.0.0.1:11436/inference", "omnilingual", "ar")
                .expect("spawn Omnilingual ar");
        assert_eq!(w_ar.device, "ONNX");
        assert_eq!(w_ar.model, "omnilingual-300m-ctc-int8");
        let _ = w_ar.transcribe_wav_with_prompt(&wav_dir.join("ar_07.wav"), &[]);
        let (ar_txt, ar_ms) = w_ar
            .transcribe_wav_with_prompt(&wav_dir.join("ar_07.wav"), &[])
            .expect("ar");
        println!("OMNILINGUAL ar_07 | {ar_ms}ms | {ar_txt:?}");
        assert!(!ar_txt.is_empty());
        assert!(ar_ms < 600);
    }
}
