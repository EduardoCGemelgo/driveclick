/// Checks if a short spoken utterance is an immediate abort/stop command.
pub fn is_abort_command(text: &str) -> bool {
    let cleaned = text
        .trim()
        .to_lowercase()
        .trim_matches(|c: char| !c.is_alphanumeric() && !c.is_whitespace())
        .to_string();
    let tokens: Vec<&str> = cleaned.split_whitespace().collect();
    if tokens.is_empty() || tokens.len() > 2 {
        return false;
    }
    let is_stop_verb = |w: &str| {
        matches!(
            w,
            "para" | "parar" | "pare" | "cancela" | "cancelar" | "stop" | "abort"
        )
    };
    if tokens.len() == 1 {
        is_stop_verb(tokens[0])
    } else {
        is_stop_verb(tokens[0])
            && matches!(
                tokens[1],
                "agora" | "tudo" | "isso" | "ja" | "já" | "aqui" | "imediatamente"
            )
    }
}

/// Deterministically splits a natural-language Portuguese/English voice command
/// into short atomic steps so Jev evaluates one simple action at a time.
pub fn split_into_steps(raw: &str) -> Vec<String> {
    let mut parts = split_outside_quotes(raw);
    let mut steps = Vec::new();
    for part in parts.drain(..) {
        let cleaned = strip_leading_fillers(&part);
        if cleaned.chars().count() >= 3 {
            steps.push(cleaned);
        }
    }
    steps
}

const CONNECTORS_CONSUME: &[&str] = &[
    " e depois ",
    " depois ",
    " então ",
    " entao ",
    " aí ",
    " ai ",
    " em seguida ",
    ", e ",
    " and then ",
    " then ",
];

const CONNECTORS_KEEP_VERB: &[&str] = &[
    " e abre ",
    " e abra ",
    " e clica ",
    " e clique ",
    " e crie ",
    " e cria ",
    " e envie ",
    " e envia ",
    " e mande ",
    " e manda ",
    " e pesquisa ",
    " e pesquise ",
    " e digite ",
    " e escreva ",
    " e aperta ",
    " e aperte ",
    " e fecha ",
    " e feche ",
    " e rola ",
    " e role ",
    " e muda ",
    " e mova ",
];

fn split_outside_quotes(input: &str) -> Vec<String> {
    let mut result = Vec::new();
    let mut current = String::new();
    let mut in_quote: Option<char> = None;

    let chars: Vec<char> = input.chars().collect();
    let mut i = 0;

    while i < chars.len() {
        let ch = chars[i];
        if let Some(q) = in_quote {
            current.push(ch);
            if ch == q {
                in_quote = None;
            }
            i += 1;
            continue;
        }

        if ch == '"' || ch == '\'' {
            in_quote = Some(ch);
            current.push(ch);
            i += 1;
            continue;
        }

        if matches!(ch, '.' | ';' | '!' | '?') {
            push_trimmed(&mut result, &mut current);
            i += 1;
            continue;
        }

        // Match case-insensitively on char slice starting at i.
        let rest_lower: String = chars[i..].iter().take(20).collect::<String>().to_lowercase();

        let mut matched = false;
        for conn in CONNECTORS_CONSUME {
            if rest_lower.starts_with(conn) {
                push_trimmed(&mut result, &mut current);
                i += conn.chars().count();
                matched = true;
                break;
            }
        }
        if matched {
            continue;
        }

        for conn in CONNECTORS_KEEP_VERB {
            if rest_lower.starts_with(conn) {
                push_trimmed(&mut result, &mut current);
                // Skip leading " e " (3 chars) so the next step starts directly with the verb.
                i += 3;
                matched = true;
                break;
            }
        }
        if matched {
            continue;
        }

        current.push(ch);
        i += 1;
    }

    push_trimmed(&mut result, &mut current);
    result
}

fn push_trimmed(out: &mut Vec<String>, buf: &mut String) {
    let trimmed = buf
        .trim()
        .trim_matches(|c: char| matches!(c, ',' | '.' | ';' | '!' | '?' | ' '))
        .trim();
    if !trimmed.is_empty() {
        out.push(trimmed.to_string());
    }
    buf.clear();
}

fn strip_leading_fillers(input: &str) -> String {
    let mut s = input
        .trim()
        .trim_matches(|c: char| matches!(c, ',' | '.' | ';' | '!' | '?' | ' '))
        .to_string();

    let prefixes = [
        "jev,",
        "jev ",
        "jêviu,",
        "jêviu ",
        "jeviu,",
        "jeviu ",
        "skydive,",
        "skydive ",
        "ei,",
        "ei ",
        "por favor,",
        "por favor ",
        "eu quero que você ",
        "eu quero que voce ",
        "quero que você ",
        "quero que voce ",
        "pode ",
    ];

    loop {
        let lower = s.to_lowercase();
        let mut stripped = false;
        for p in prefixes {
            if lower.starts_with(p) {
                let drop_chars = p.chars().count();
                s = s
                    .chars()
                    .skip(drop_chars)
                    .collect::<String>()
                    .trim_start_matches(|c: char| matches!(c, ',' | ' '))
                    .to_string();
                stripped = true;
                break;
            }
        }
        if !stripped {
            break;
        }
    }

    s.trim().to_string()
}

/// Applies deterministic PT-BR phonetic fixes and fuzzy-matches misheard words
/// against live taskbar app names (e.g. "Abra o Brevia" -> "Abra o Brave").
pub fn normalize_goal_with_apps(goal: &str, taskbar_names: &[String]) -> String {
    let mut out = goal.to_string();
    let fixed_phrases = [
        ("obra de tarefas", "barra de tarefas"),
        ("abra de tarefas", "barra de tarefas"),
        ("anti gravity", "Antigravity"),
        ("anti-gravity", "Antigravity"),
        ("entigravity", "Antigravity"),
        ("entigravat", "Antigravity"),
        ("antigravite", "Antigravity"),
        ("equipédia", "Wikipedia"),
        ("equipedia", "Wikipedia"),
        ("vsco de", "VS Code"),
        ("versus code", "VS Code"),
        ("gúgol", "Google"),
        ("gugol", "Google"),
    ];
    for (bad, good) in fixed_phrases {
        out = replace_case_insensitive(&out, bad, good);
    }

    // Priority: live taskbar/window apps first, then single-word curated + Start Menu apps.
    let mut app_names = extract_short_app_names(taskbar_names);
    for term in crate::voice::hotword_library(&[]) {
        if !term.contains(' ') && !app_names.iter().any(|n| n.eq_ignore_ascii_case(&term)) {
            app_names.push(term);
        }
    }
    if app_names.is_empty() {
        return out;
    }

    let raw_words: Vec<&str> = out.split_whitespace().collect();
    let mut result_words = Vec::with_capacity(raw_words.len());
    for (wi, &raw_word) in raw_words.iter().enumerate() {
        let trimmed = raw_word.trim_matches(|c: char| !c.is_alphanumeric() && c != '-');
        let prefix_len = raw_word.find(trimmed).unwrap_or(0);
        let suffix_start = prefix_len + trimmed.len();
        let prefix = &raw_word[..prefix_len];
        let suffix = &raw_word[suffix_start..];

        let t_low = trimmed.to_lowercase();
        let t_chars = t_low.chars().count();
        let mut replacement: Option<&str> = None;

        let allow_fuzzy = raw_words.len() == 1 || has_app_context(&raw_words[..wi]);
        let protected_common = matches!(
            t_low.as_str(),
            "brilho" | "barra" | "lateral" | "tela" | "arquivo" | "nova" | "novo" | "aba" | "texto" | "página" | "pagina"
        );
        if t_chars >= 4 && !is_command_verb(&t_low) && !protected_common && allow_fuzzy {
            let exact = app_names.iter().any(|a| a.to_lowercase() == t_low);
            if !exact {
                let first_w = fold_ascii_first(&t_low);
                let t_ph = phonetic_pt_en(&t_low);
                let t_ph_first = t_ph.chars().next().unwrap_or('\0');
                let mut best_score: f32 = 0.0;
                for app in &app_names {
                    if app.contains(' ') {
                        continue;
                    }
                    let a_low = app.to_lowercase();
                    let a_chars = a_low.chars().count();
                    if a_chars < 4 {
                        continue;
                    }
                    let max_len = t_chars.max(a_chars);
                    let dist = levenshtein(&t_low, &a_low);
                    let same_first = fold_ascii_first(&a_low) == first_w;
                    let same_skeleton = consonant_skeleton(&t_low) == consonant_skeleton(&a_low);
                    let lev_close = same_first
                        && ((dist <= 2 && dist * 2 <= max_len)
                            || (same_skeleton && dist <= 3 && dist * 2 <= max_len));

                    let a_ph = phonetic_pt_en(&a_low);
                    let same_ph_first = a_ph.chars().next().unwrap_or('\0') == t_ph_first;
                    let ph_sim = if t_ph.len() >= 3 && a_ph.len() >= 3 {
                        phonetic_ngram_cosine(&t_ph, &a_ph)
                    } else {
                        0.0
                    };
                    let ph_close = (same_ph_first && ph_sim >= 0.72) || ph_sim >= 0.78;

                    if lev_close || ph_close {
                        let lev_score = 1.0 - (dist as f32 / max_len as f32);
                        let score = ph_sim.max(lev_score) + if lev_close { 0.05 } else { 0.0 };
                        if score > best_score {
                            best_score = score;
                            replacement = Some(app.as_str());
                        }
                    }
                }
            }
        }

        if let Some(rep) = replacement {
            result_words.push(format!("{prefix}{rep}{suffix}"));
        } else {
            result_words.push(raw_word.to_string());
        }
    }

    result_words.join(" ")
}

fn has_app_context(prev_words: &[&str]) -> bool {
    let mut meaningful_checked = 0usize;
    for raw in prev_words.iter().rev() {
        let w = raw
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '-')
            .to_lowercase();
        if w.is_empty() {
            continue;
        }
        if matches!(
            w.as_str(),
            "o" | "a" | "os" | "as" | "no" | "na" | "do" | "da" | "para" | "pro" | "pra" | "em"
        ) {
            continue;
        }
        meaningful_checked += 1;
        if matches!(
            w.as_str(),
            "abra"
                | "abre"
                | "abrir"
                | "foque"
                | "foca"
                | "mude"
                | "troque"
                | "feche"
                | "fecha"
                | "clique"
                | "clica"
                | "pesquise"
                | "pesquisa"
                | "busque"
                | "busca"
                | "acesse"
                | "acessa"
                | "mostre"
                | "mostra"
                | "minimize"
                | "maximize"
                | "restaure"
                | "ícone"
                | "icone"
                | "app"
                | "programa"
                | "janela"
                | "tarefas"
        ) {
            return true;
        }
        if meaningful_checked >= 2 {
            break;
        }
    }
    false
}

fn is_command_verb(word: &str) -> bool {
    matches!(
        word,
        "abre"
            | "abra"
            | "abrir"
            | "acessa"
            | "acesse"
            | "acessar"
            | "pesquisa"
            | "pesquise"
            | "pesquisar"
            | "busca"
            | "busque"
            | "buscar"
            | "procura"
            | "procure"
            | "procurar"
            | "clica"
            | "clique"
            | "clicar"
            | "fecha"
            | "feche"
            | "fechar"
            | "digita"
            | "digite"
            | "digitar"
            | "escreve"
            | "escreva"
            | "escrever"
            | "inicia"
            | "inicie"
            | "iniciar"
            | "aperta"
            | "aperte"
            | "rola"
            | "role"
            | "mova"
            | "muda"
    )
}

fn extract_short_app_names(taskbar_names: &[String]) -> Vec<String> {
    let mut names = Vec::new();
    for full in taskbar_names {
        let head = full.split(" - ").next().unwrap_or(full).trim();
        let clean = head
            .strip_suffix(" fixado")
            .or_else(|| head.strip_suffix(" fixada"))
            .unwrap_or(head)
            .trim();
        if !clean.is_empty() && !names.iter().any(|n: &String| n.eq_ignore_ascii_case(clean)) {
            names.push(clean.to_string());
        }
    }
    names
}

fn replace_case_insensitive(text: &str, needle: &str, replacement: &str) -> String {
    let t_chars: Vec<char> = text.chars().collect();
    let n_chars: Vec<char> = needle.to_lowercase().chars().collect();
    if n_chars.is_empty() || t_chars.len() < n_chars.len() {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < t_chars.len() {
        if i + n_chars.len() <= t_chars.len() {
            let matches = (0..n_chars.len()).all(|k| {
                t_chars[i + k]
                    .to_lowercase()
                    .next()
                    .unwrap_or(t_chars[i + k])
                    == n_chars[k]
            });
            if matches {
                out.push_str(replacement);
                i += n_chars.len();
                continue;
            }
        }
        out.push(t_chars[i]);
        i += 1;
    }
    out
}

fn phonetic_pt_en(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        let mapped = match ch.to_ascii_lowercase() {
            'á' | 'à' | 'â' | 'ã' | 'ä' => 'a',
            'é' | 'è' | 'ê' | 'ë' => 'e',
            'í' | 'ì' | 'î' | 'ï' => 'i',
            'ó' | 'ò' | 'ô' | 'õ' | 'ö' => 'o',
            'ú' | 'ù' | 'û' | 'ü' => 'u',
            'ç' => 's',
            'a'..='z' | '0'..='9' => ch.to_ascii_lowercase(),
            _ => continue,
        };
        out.push(mapped);
    }
    for (a, b) in [
        ("ph", "f"),
        ("wh", "v"),
        ("th", "t"),
        ("sh", "x"),
        ("ch", "x"),
        ("qu", "k"),
        ("ck", "k"),
        ("gh", "g"),
        ("gu", "g"),
        ("ci", "si"),
        ("ce", "se"),
        ("tz", "ts"),
        ("zz", "s"),
        ("ss", "s"),
        ("cc", "k"),
        ("w", "v"),
        ("y", "i"),
        ("z", "s"),
        ("j", "g"),
        ("h", ""),
        ("c", "k"),
    ] {
        out = out.replace(a, b);
    }
    let mut collapsed = String::with_capacity(out.len());
    let mut prev: Option<char> = None;
    for ch in out.chars() {
        let v = match ch {
            'e' => 'i',
            'o' => 'u',
            _ => ch,
        };
        if prev != Some(v) {
            collapsed.push(v);
            prev = Some(v);
        }
    }
    collapsed
}

fn char_ngrams_counts(s: &str) -> std::collections::HashMap<String, usize> {
    let padded = format!("^{s}$");
    let chars: Vec<char> = padded.chars().collect();
    let mut map = std::collections::HashMap::new();
    for n in [2usize, 3usize] {
        if chars.len() >= n {
            for win in chars.windows(n) {
                let g: String = win.iter().collect();
                *map.entry(g).or_insert(0) += 1;
            }
        }
    }
    map
}

fn phonetic_ngram_cosine(a: &str, b: &str) -> f32 {
    let ga = char_ngrams_counts(a);
    let gb = char_ngrams_counts(b);
    if ga.is_empty() || gb.is_empty() {
        return 0.0;
    }
    let mut dot = 0usize;
    for (k, va) in &ga {
        if let Some(vb) = gb.get(k) {
            dot += va * vb;
        }
    }
    if dot == 0 {
        return 0.0;
    }
    let na = (ga.values().map(|v| v * v).sum::<usize>() as f32).sqrt();
    let nb = (gb.values().map(|v| v * v).sum::<usize>() as f32).sqrt();
    dot as f32 / (na * nb)
}

fn consonant_skeleton(s: &str) -> String {
    s.chars()
        .filter(|c| !matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'á' | 'à' | 'â' | 'ã' | 'é' | 'ê' | 'í' | 'ó' | 'ô' | 'õ' | 'ú'))
        .collect()
}

fn fold_ascii_first(s: &str) -> char {
    match s.chars().next().unwrap_or('\0') {
        'á' | 'à' | 'â' | 'ã' | 'ä' => 'a',
        'é' | 'è' | 'ê' | 'ë' => 'e',
        'í' | 'ì' | 'î' | 'ï' => 'i',
        'ó' | 'ò' | 'ô' | 'õ' | 'ö' => 'o',
        'ú' | 'ù' | 'û' | 'ü' => 'u',
        'ç' => 'c',
        c => c,
    }
}

fn levenshtein(a: &str, b: &str) -> usize {
    let a_ch: Vec<char> = a.chars().collect();
    let b_ch: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b_ch.len()).collect();
    let mut curr = vec![0usize; b_ch.len() + 1];
    for (i, ca) in a_ch.iter().enumerate() {
        curr[0] = i + 1;
        for (j, cb) in b_ch.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b_ch.len()]
}

#[cfg(test)]
mod tests {
    use super::{is_abort_command, normalize_goal_with_apps, split_into_steps};

    #[test]
    fn test_split_multistep_portuguese() {
        let input = "Jev, eu quero que você abra o Antigravity na barra de tarefas e depois clique em configurações";
        let steps = split_into_steps(input);
        assert_eq!(
            steps,
            vec![
                "abra o Antigravity na barra de tarefas",
                "clique em configurações",
            ]
        );
    }

    #[test]
    fn test_split_preserves_quotes_and_verbs() {
        let input = "pesquise \"a e b. c\" e aperte enter";
        let steps = split_into_steps(input);
        assert_eq!(steps, vec!["pesquise \"a e b. c\"", "aperte enter"]);
    }

    #[test]
    fn test_split_verb_connector() {
        let input = "Jêviu, abra o Brave e pesquisa rust windows";
        let steps = split_into_steps(input);
        assert_eq!(steps, vec!["abra o Brave", "pesquisa rust windows"]);
        assert_eq!(
            split_into_steps("abra o claude e crie uma nova sessão"),
            vec!["abra o claude", "crie uma nova sessão"]
        );
    }

    #[test]
    fn test_abort_command() {
        assert!(is_abort_command("para"));
        assert!(is_abort_command("Cancelar!"));
        assert!(is_abort_command("stop"));
        assert!(is_abort_command("para agora"));
        assert!(is_abort_command("pare já"));
        assert!(is_abort_command("cancelar isso"));
        assert!(is_abort_command("stop tudo"));
        assert!(!is_abort_command("abre configurações"));
        assert!(!is_abort_command("clique em parar o vídeo"));
    }

    #[test]
    fn test_normalize_goal_with_taskbar_apps() {
        let apps = vec![
            "Brave - 1 janela em execução fixado".to_string(),
            "Antigravity - 1 janela em execução".to_string(),
            "Configurações - 1 janela em execução".to_string(),
            "Pesquisar".to_string(),
        ];
        assert_eq!(normalize_goal_with_apps("Abra o Brevia", &apps), "Abra o Brave");
        assert_eq!(normalize_goal_with_apps("abra o Breve", &apps), "abra o Brave");
        assert_eq!(
            normalize_goal_with_apps("crie um comentário breve sobre open source", &apps),
            "crie um comentário breve sobre open source"
        );
        assert_eq!(
            normalize_goal_with_apps("abra o anti gravity na obra de tarefas", &apps),
            "abra o Antigravity na barra de tarefas"
        );
        assert_eq!(
            normalize_goal_with_apps("clique na barra lateral", &apps),
            "clique na barra lateral"
        );
        assert_eq!(
            normalize_goal_with_apps("pesquisa wikipedia", &apps),
            "pesquisa wikipedia"
        );
        assert_eq!(
            normalize_goal_with_apps("Pesquise o Equipédia no Google", &apps),
            "Pesquise o Wikipedia no Google"
        );
        assert_eq!(
            normalize_goal_with_apps("Abra o Brevo", &apps),
            "Abra o Brave"
        );
        assert_eq!(
            normalize_goal_with_apps("Abra o EntiGravity e crie uma nova aba", &apps),
            "Abra o Antigravity e crie uma nova aba"
        );
        assert_eq!(
            normalize_goal_with_apps("aumente o brilho da tela", &apps),
            "aumente o brilho da tela"
        );
        assert_eq!(
            normalize_goal_with_apps("Abra o antigravite na barra de tarefas", &apps),
            "Abra o Antigravity na barra de tarefas"
        );
        assert_eq!(
            normalize_goal_with_apps("Click versus code and save the file", &apps),
            "Click VS Code and save the file"
        );
    }
}
