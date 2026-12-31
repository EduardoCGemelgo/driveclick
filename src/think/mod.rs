use std::time::Duration;

use anyhow::{bail, Context, Result};
use reqwest::blocking::Client;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::config::Config;

const ALLOWED_KEYS: &[&str] = &[
    "enter", "escape", "tab", "backspace", "ctrl_l", "ctrl_t", "ctrl_w", "ctrl_tab", "ctrl_r",
    "ctrl_z", "ctrl_c", "ctrl_v", "ctrl_a", "ctrl_s", "alt_left", "alt_tab", "win", "win_i",
    "win_e", "win_d",
];

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct GeneratedText {
    pub text: String,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct DecomposedPlan {
    pub steps: Vec<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct RecoveryAdvice {
    pub next_subgoal: Option<String>,
    pub key: Option<String>,
    pub reason: String,
}

#[derive(Debug, Deserialize)]
struct ChatCompletionResponse {
    choices: Vec<ChatChoice>,
}

#[derive(Debug, Deserialize)]
struct ChatChoice {
    message: ChatMessage,
}

#[derive(Debug, Deserialize)]
struct ChatMessage {
    content: String,
}

#[derive(Clone)]
pub struct ThinkClient {
    http: Client,
    pub url: String,
    pub model: String,
    api_key: Option<String>,
}

impl ThinkClient {
    pub fn new(cfg: &Config) -> Result<Self> {
        let http = Client::builder()
            .timeout(Duration::from_secs(15))
            .build()
            .context("Falha ao criar cliente HTTP do Sistema 2")?;
        Ok(Self {
            http,
            url: cfg.llm_url.clone(),
            model: cfg.llm_model.clone(),
            api_key: cfg.llm_api_key.clone(),
        })
    }

    pub fn is_reachable(&self) -> bool {
        let probe_client = match Client::builder().timeout(Duration::from_millis(1500)).build() {
            Ok(c) => c,
            Err(_) => return false,
        };
        let base = self
            .url
            .split("/v1/")
            .next()
            .unwrap_or(&self.url)
            .trim_end_matches('/');
        let urls = [format!("{base}/api/tags"), format!("{base}/v1/models")];
        for u in urls {
            let mut req = probe_client.get(&u);
            if let Some(key) = &self.api_key {
                req = req.bearer_auth(key);
            }
            if let Ok(resp) = req.send() {
                if resp.status().is_success() {
                    return true;
                }
            }
        }
        false
    }

    pub fn generate_text_for_field(
        &self,
        goal: &str,
        window_title: &str,
        field_label: &str,
    ) -> Result<String> {
        let system = "Escreva diretamente o texto final pedido pelo usuário para digitar no campo ativo, em português natural e conciso (1 a 3 frases). Nunca repita instruções como 'crie um prompt' ou 'redija um texto'. Responda SOMENTE JSON: {\"text\": \"...\"}";
        let user = format!(
            "Meta do usuário: {goal}\nJanela ativa: {window_title}\nCampo alvo: {field_label}"
        );
        let raw = self.chat_json(system, &user, 260)?;
        let parsed = parse_generated_text(&raw)?;
        Ok(parsed.text)
    }

    pub fn decompose_goal(
        &self,
        goal: &str,
        window_title: &str,
        taskbar_apps: &[String],
    ) -> Result<Vec<String>> {
        let system = "Você é o módulo planejador de um agente desktop Windows. Quebre a meta em 1 a 5 etapas curtas e atômicas em português. Responda SOMENTE JSON válido no formato {\"steps\": [\"...\"]}.";
        let apps = taskbar_apps.join(", ");
        let user = format!(
            "Meta: {goal}\nJanela ativa: {window_title}\nApps na barra: {apps}"
        );
        let raw = self.chat_json(system, &user, 220)?;
        let parsed = parse_decomposed_plan(&raw)?;
        Ok(parsed.steps)
    }

    pub fn recover_from_block(
        &self,
        goal: &str,
        window_title: &str,
        process: &str,
        elements_preview: &[String],
        history: &[String],
    ) -> Result<RecoveryAdvice> {
        let allowed = ALLOWED_KEYS.join(", ");
        let system = format!(
            "Você é o módulo de recuperação (Sistema 2) de um agente desktop Windows. Quando o Sistema 1 trava, sugira UM atalho válido ({allowed}) OU uma reformulação curta da meta. Responda SOMENTE JSON: {{\"next_subgoal\": string|null, \"key\": string|null, \"reason\": string}}."
        );
        let elems = elements_preview.join(" | ");
        let hist = history.join(" -> ");
        let user = format!(
            "Meta: {goal}\nJanela: {window_title} ({process})\nElementos: {elems}\nHistórico: {hist}"
        );
        let raw = self.chat_json(&system, &user, 160)?;
        parse_recovery_advice(&raw)
    }

    fn chat_json(&self, system: &str, user: &str, max_tokens: u32) -> Result<String> {
        let body = json!({
            "model": self.model,
            "temperature": 0.2,
            "max_tokens": max_tokens,
            "response_format": { "type": "json_object" },
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user}
            ]
        });

        let mut req = self.http.post(&self.url).json(&body);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }

        let resp = req.send().context("Falha ao contatar LLM Sistema 2")?;
        let status = resp.status();
        if !status.is_success() {
            let txt = resp.text().unwrap_or_default();
            bail!("Sistema 2 retornou HTTP {status}: {txt}");
        }

        let parsed: ChatCompletionResponse = resp
            .json()
            .context("Resposta inválida do endpoint OpenAI-compatível")?;
        let content = parsed
            .choices
            .first()
            .map(|c| c.message.content.clone())
            .unwrap_or_default();
        if content.trim().is_empty() {
            bail!("Sistema 2 retornou resposta vazia");
        }
        Ok(content)
    }
}

pub fn extract_first_json_object(raw: &str) -> &str {
    let trimmed = raw.trim();
    let Some(start) = trimmed.find('{') else {
        return trimmed;
    };
    let mut depth = 0usize;
    let mut in_str = false;
    let mut escaped = false;
    for (idx, ch) in trimmed[start..].char_indices() {
        if in_str {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        match ch {
            '"' => in_str = true,
            '{' => depth += 1,
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return &trimmed[start..=start + idx];
                }
            }
            _ => {}
        }
    }
    trimmed
}

pub fn strip_json_fence(raw: &str) -> &str {
    let trimmed = raw.trim();
    let inner = if let Some(rest) = trimmed.strip_prefix("```") {
        let without_lang = rest
            .strip_prefix("json")
            .or_else(|| rest.strip_prefix("JSON"))
            .unwrap_or(rest);
        let body = without_lang.trim_start();
        if let Some(end) = body.rfind("```") {
            body[..end].trim()
        } else {
            body.trim()
        }
    } else {
        trimmed
    };
    extract_first_json_object(inner)
}

pub fn parse_generated_text(raw: &str) -> Result<GeneratedText> {
    let cleaned = strip_json_fence(raw);
    let parsed: GeneratedText =
        serde_json::from_str(cleaned).with_context(|| format!("JSON inválido: {cleaned}"))?;
    let text = parsed.text.trim().to_string();
    if text.is_empty() {
        bail!("Campo 'text' vazio na resposta do Sistema 2");
    }
    Ok(GeneratedText { text })
}

pub fn parse_decomposed_plan(raw: &str) -> Result<DecomposedPlan> {
    let cleaned = strip_json_fence(raw);
    let parsed: DecomposedPlan =
        serde_json::from_str(cleaned).with_context(|| format!("JSON inválido: {cleaned}"))?;
    let steps: Vec<String> = parsed
        .steps
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .take(5)
        .collect();
    if steps.is_empty() {
        bail!("Lista 'steps' vazia na resposta do Sistema 2");
    }
    Ok(DecomposedPlan { steps })
}

pub fn parse_recovery_advice(raw: &str) -> Result<RecoveryAdvice> {
    let cleaned = strip_json_fence(raw);
    let mut parsed: RecoveryAdvice =
        serde_json::from_str(cleaned).with_context(|| format!("JSON inválido: {cleaned}"))?;
    parsed.key = parsed.key.and_then(|k| {
        let norm = k.trim().to_lowercase();
        if ALLOWED_KEYS.contains(&norm.as_str()) {
            Some(norm)
        } else {
            None
        }
    });
    parsed.next_subgoal = parsed
        .next_subgoal
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::{parse_decomposed_plan, parse_generated_text, parse_recovery_advice};

    #[test]
    fn test_parse_generated_text_plain_and_fenced() {
        assert_eq!(
            parse_generated_text(r#"{"text": "Olá, tudo bem?"}"#).unwrap().text,
            "Olá, tudo bem?"
        );
        assert_eq!(
            parse_generated_text("```json\n{\"text\": \"Relatório pronto\"}\n```")
                .unwrap()
                .text,
            "Relatório pronto"
        );
        assert!(parse_generated_text("sem json").is_err());
    }

    #[test]
    fn test_parse_decomposed_plan() {
        let ok = parse_decomposed_plan(
            "```json\n{\"steps\": [\"abra o Brave\", \"abra nova aba\", \"\", \"a\", \"b\", \"c\", \"d\"]}\n```",
        )
        .unwrap();
        assert_eq!(ok.steps.len(), 5);
        assert_eq!(ok.steps[0], "abra o Brave");
        assert!(parse_decomposed_plan(r#"{"steps": []}"#).is_err());
    }

    #[test]
    fn test_parse_recovery_advice_filters_invalid_key() {
        let adv = parse_recovery_advice(
            r#"{"next_subgoal": "abra o menu iniciar", "key": "ctrl_t", "reason": "nova aba"}"#,
        )
        .unwrap();
        assert_eq!(adv.key.as_deref(), Some("ctrl_t"));
        assert_eq!(adv.next_subgoal.as_deref(), Some("abra o menu iniciar"));

        let bad_key = parse_recovery_advice(
            "```json\n{\"next_subgoal\": null, \"key\": \"rm_rf\", \"reason\": \"invalido\"}\n```",
        )
        .unwrap();
        assert_eq!(bad_key.key, None);
        assert!(parse_recovery_advice("not json").is_err());

        let trailing = parse_recovery_advice(
            r#"Resposta: {"next_subgoal": null, "key": "ctrl_tab", "reason": "ok"}}JSON{}"#,
        )
        .unwrap();
        assert_eq!(trailing.key.as_deref(), Some("ctrl_tab"));
        assert_eq!(trailing.reason, "ok");
    }
}
