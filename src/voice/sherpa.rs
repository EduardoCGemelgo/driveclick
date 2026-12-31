use std::ffi::{c_char, c_void, CStr, CString};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use windows::core::{PCSTR, PCWSTR};
use windows::Win32::Foundation::{FreeLibrary, HMODULE};
use windows::Win32::System::LibraryLoader::{
    GetProcAddress, LoadLibraryExW, LOAD_WITH_ALTERED_SEARCH_PATH,
};

// Exact C ABI mirror of sherpa-onnx 2.0.4 c-api.h.
#[repr(C)]
struct FeatureConfig {
    sample_rate: i32,
    feature_dim: i32,
}

#[repr(C)]
struct OfflineTransducerModelConfig {
    encoder: *const c_char,
    decoder: *const c_char,
    joiner: *const c_char,
}

#[repr(C)]
struct OfflineParaformerModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct OfflineNemoEncDecCtcModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct OfflineWhisperModelConfig {
    encoder: *const c_char,
    decoder: *const c_char,
    language: *const c_char,
    task: *const c_char,
    tail_paddings: i32,
    enable_token_timestamps: i32,
    enable_segment_timestamps: i32,
}

#[repr(C)]
struct OfflineTdnnModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct OfflineLMConfig {
    model: *const c_char,
    scale: f32,
}

#[repr(C)]
struct OfflineSenseVoiceModelConfig {
    model: *const c_char,
    language: *const c_char,
    use_itn: i32,
}

#[repr(C)]
struct OfflineMoonshineModelConfig {
    preprocessor: *const c_char,
    encoder: *const c_char,
    uncached_decoder: *const c_char,
    cached_decoder: *const c_char,
    merged_decoder: *const c_char,
}

#[repr(C)]
struct OfflineFireRedAsrModelConfig {
    encoder: *const c_char,
    decoder: *const c_char,
}

#[repr(C)]
struct OfflineDolphinModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct OfflineZipformerCtcModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct OfflineCanaryModelConfig {
    encoder: *const c_char,
    decoder: *const c_char,
    src_lang: *const c_char,
    tgt_lang: *const c_char,
    use_pnc: i32,
}

#[repr(C)]
struct OfflineWenetCtcModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct OfflineOmnilingualAsrCtcModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct OfflineMedAsrCtcModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct OfflineFunASRNanoModelConfig {
    encoder_adaptor: *const c_char,
    llm: *const c_char,
    embedding: *const c_char,
    tokenizer: *const c_char,
    system_prompt: *const c_char,
    user_prompt: *const c_char,
    max_new_tokens: i32,
    temperature: f32,
    top_p: f32,
    seed: i32,
    language: *const c_char,
    itn: i32,
    hotwords: *const c_char,
}

#[repr(C)]
struct OfflineFireRedAsrCtcModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct OfflineQwen3ASRModelConfig {
    conv_frontend: *const c_char,
    encoder: *const c_char,
    decoder: *const c_char,
    tokenizer: *const c_char,
    max_total_len: i32,
    max_new_tokens: i32,
    temperature: f32,
    top_p: f32,
    seed: i32,
    hotwords: *const c_char,
}

#[repr(C)]
struct OfflineCohereTranscribeModelConfig {
    encoder: *const c_char,
    decoder: *const c_char,
    language: *const c_char,
    use_punct: i32,
    use_itn: i32,
}

#[repr(C)]
struct OfflineW2vBertCtcModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct KaldiModelConfig {
    model_dir: *const c_char,
}

#[repr(C)]
struct HomophoneReplacerConfig {
    dict_dir: *const c_char,
    lexicon: *const c_char,
    rule_fsts: *const c_char,
}

#[repr(C)]
struct OfflineCtcFstDecoderConfig {
    graph: *const c_char,
    max_active: i32,
}

#[repr(C)]
struct OfflineModelConfig {
    transducer: OfflineTransducerModelConfig,
    paraformer: OfflineParaformerModelConfig,
    nemo_ctc: OfflineNemoEncDecCtcModelConfig,
    whisper: OfflineWhisperModelConfig,
    tdnn: OfflineTdnnModelConfig,
    tokens: *const c_char,
    num_threads: i32,
    debug: i32,
    provider: *const c_char,
    model_type: *const c_char,
    modeling_unit: *const c_char,
    bpe_vocab: *const c_char,
    telespeech_ctc: *const c_char,
    sense_voice: OfflineSenseVoiceModelConfig,
    moonshine: OfflineMoonshineModelConfig,
    fire_red_asr: OfflineFireRedAsrModelConfig,
    dolphin: OfflineDolphinModelConfig,
    zipformer_ctc: OfflineZipformerCtcModelConfig,
    canary: OfflineCanaryModelConfig,
    wenet_ctc: OfflineWenetCtcModelConfig,
    omnilingual: OfflineOmnilingualAsrCtcModelConfig,
    medasr: OfflineMedAsrCtcModelConfig,
    funasr_nano: OfflineFunASRNanoModelConfig,
    fire_red_asr_ctc: OfflineFireRedAsrCtcModelConfig,
    qwen3_asr: OfflineQwen3ASRModelConfig,
    cohere_transcribe: OfflineCohereTranscribeModelConfig,
    w2v_bert_ctc: OfflineW2vBertCtcModelConfig,
    kaldi: KaldiModelConfig,
}

#[repr(C)]
struct OfflineRecognizerConfig {
    feat_config: FeatureConfig,
    model_config: OfflineModelConfig,
    lm_config: OfflineLMConfig,
    decoding_method: *const c_char,
    max_active_paths: i32,
    hotwords_file: *const c_char,
    hotwords_score: f32,
    rule_fsts: *const c_char,
    rule_fars: *const c_char,
    blank_penalty: f32,
    hr: HomophoneReplacerConfig,
    ctc_fst_decoder_config: OfflineCtcFstDecoderConfig,
}

type FnCreateRecognizer = unsafe extern "C" fn(*const OfflineRecognizerConfig) -> *const c_void;
type FnDestroyRecognizer = unsafe extern "C" fn(*const c_void);
type FnCreateStream = unsafe extern "C" fn(*const c_void) -> *const c_void;
type FnCreateStreamWithHotwords =
    unsafe extern "C" fn(*const c_void, *const c_char) -> *const c_void;
type FnDestroyStream = unsafe extern "C" fn(*const c_void);
type FnAcceptWaveform = unsafe extern "C" fn(*const c_void, i32, *const f32, i32);
type FnDecodeStream = unsafe extern "C" fn(*const c_void, *const c_void);
type FnGetResultJson = unsafe extern "C" fn(*const c_void) -> *const c_char;
type FnDestroyResultJson = unsafe extern "C" fn(*const c_char);

#[derive(Debug, Deserialize)]
struct SherpaResultJson {
    #[serde(default)]
    text: String,
}

pub struct SherpaEngine {
    dll: HMODULE,
    recognizer: *const c_void,
    fn_destroy_recognizer: FnDestroyRecognizer,
    fn_create_stream: FnCreateStream,
    fn_create_stream_with_hotwords: Option<FnCreateStreamWithHotwords>,
    fn_destroy_stream: FnDestroyStream,
    fn_accept_waveform: FnAcceptWaveform,
    fn_decode_stream: FnDecodeStream,
    fn_get_result_json: FnGetResultJson,
    fn_destroy_result_json: FnDestroyResultJson,
    supports_hotwords: bool,
    _hotwords_file: Option<PathBuf>,
    pub model_label: String,
}

// sherpa-onnx OfflineRecognizer is safe to move across threads when guarded by &mut self.
unsafe impl Send for SherpaEngine {}

impl Drop for SherpaEngine {
    fn drop(&mut self) {
        unsafe {
            if !self.recognizer.is_null() {
                (self.fn_destroy_recognizer)(self.recognizer);
                self.recognizer = std::ptr::null();
            }
            if !self.dll.is_invalid() {
                let _ = FreeLibrary(self.dll);
            }
        }
    }
}

unsafe fn load_sym<T: Copy>(dll: HMODULE, name: &str) -> Result<T> {
    let c_name = CString::new(name)?;
    let proc_opt = GetProcAddress(dll, PCSTR(c_name.as_ptr() as *const u8));
    let Some(proc_fn) = proc_opt else {
        bail!("Símbolo ausente em sherpa-onnx-c-api.dll: {name}");
    };
    Ok(std::mem::transmute_copy::<
        unsafe extern "system" fn() -> isize,
        T,
    >(&proc_fn))
}

fn c_path(p: &Path) -> Result<CString> {
    let s = p
        .to_str()
        .with_context(|| format!("Caminho não-UTF8: {}", p.display()))?;
    CString::new(s).with_context(|| format!("Caminho inválido: {s}"))
}

fn sanitize_parakeet_hotwords(raw: &[String], max_count: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for h in raw {
        if out.len() >= max_count {
            break;
        }
        let t = h.trim();
        let len = t.chars().count();
        if !(2..=32).contains(&len) {
            continue;
        }
        // Reject punctuation/brackets (e.g. "Application Verifier (WOW)") because a single
        // <unk> token makes sherpa-onnx discard the ENTIRE hotwords batch.
        if !t
            .chars()
            .all(|c| c.is_alphanumeric() || matches!(c, ' ' | '-' | '.'))
        {
            continue;
        }
        let low = t.to_lowercase();
        if seen.insert(low) {
            out.push(t.to_string());
        }
    }
    out
}

fn write_base_hotwords_file(base_hotwords: &[String]) -> Result<PathBuf> {
    let path = std::env::temp_dir().join("driveclick_parakeet_hotwords.txt");
    let lines = sanitize_parakeet_hotwords(base_hotwords, 80);
    let body = if lines.is_empty() {
        String::new()
    } else {
        format!("{}\n", lines.join("\n"))
    };
    std::fs::write(&path, body)
        .with_context(|| format!("Falha ao gravar hotwords em {}", path.display()))?;
    Ok(path)
}

impl SherpaEngine {
    fn init_with_config(
        dll_path: &Path,
        model_label: String,
        supports_hotwords: bool,
        hotwords_file: Option<PathBuf>,
        build_cfg: impl FnOnce() -> Result<OfflineRecognizerConfig>,
    ) -> Result<Self> {
        let wide_dll: Vec<u16> = dll_path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let dll = unsafe {
            LoadLibraryExW(
                PCWSTR(wide_dll.as_ptr()),
                None,
                LOAD_WITH_ALTERED_SEARCH_PATH,
            )
        }
        .with_context(|| format!("Falha ao carregar {}", dll_path.display()))?;

        let init_res = (|| -> Result<Self> {
            let fn_create_recognizer: FnCreateRecognizer =
                unsafe { load_sym(dll, "SherpaOnnxCreateOfflineRecognizer")? };
            let fn_destroy_recognizer: FnDestroyRecognizer =
                unsafe { load_sym(dll, "SherpaOnnxDestroyOfflineRecognizer")? };
            let fn_create_stream: FnCreateStream =
                unsafe { load_sym(dll, "SherpaOnnxCreateOfflineStream")? };
            let fn_create_stream_with_hotwords: Option<FnCreateStreamWithHotwords> =
                unsafe { load_sym(dll, "SherpaOnnxCreateOfflineStreamWithHotwords").ok() };
            let fn_destroy_stream: FnDestroyStream =
                unsafe { load_sym(dll, "SherpaOnnxDestroyOfflineStream")? };
            let fn_accept_waveform: FnAcceptWaveform =
                unsafe { load_sym(dll, "SherpaOnnxAcceptWaveformOffline")? };
            let fn_decode_stream: FnDecodeStream =
                unsafe { load_sym(dll, "SherpaOnnxDecodeOfflineStream")? };
            let fn_get_result_json: FnGetResultJson =
                unsafe { load_sym(dll, "SherpaOnnxGetOfflineStreamResultAsJson")? };
            let fn_destroy_result_json: FnDestroyResultJson =
                unsafe { load_sym(dll, "SherpaOnnxDestroyOfflineStreamResultJson")? };

            let cfg = build_cfg()?;
            let recognizer = unsafe { fn_create_recognizer(&cfg) };
            if recognizer.is_null() {
                bail!("SherpaOnnxCreateOfflineRecognizer retornou NULL para {model_label}");
            }

            Ok(Self {
                dll,
                recognizer,
                fn_destroy_recognizer,
                fn_create_stream,
                fn_create_stream_with_hotwords,
                fn_destroy_stream,
                fn_accept_waveform,
                fn_decode_stream,
                fn_get_result_json,
                fn_destroy_result_json,
                supports_hotwords,
                _hotwords_file: hotwords_file,
                model_label,
            })
        })();

        if init_res.is_err() {
            unsafe {
                let _ = FreeLibrary(dll);
            }
        }
        init_res
    }

    pub fn load_parakeet(
        dll_path: &Path,
        model_dir: &Path,
        threads: i32,
        hotwords_score: f32,
        base_hotwords: &[String],
    ) -> Result<Self> {
        let encoder = model_dir.join("encoder.int8.onnx");
        let decoder = model_dir.join("decoder.int8.onnx");
        let joiner = model_dir.join("joiner.int8.onnx");
        let tokens = model_dir.join("tokens.txt");
        let bpe_vocab = model_dir.join("bpe.vocab");
        for req in [&encoder, &decoder, &joiner, &tokens, &bpe_vocab] {
            if !req.is_file() {
                bail!("Arquivo Parakeet ausente: {}", req.display());
            }
        }

        let hw_file = write_base_hotwords_file(base_hotwords)?;
        let c_enc = c_path(&encoder)?;
        let c_dec = c_path(&decoder)?;
        let c_join = c_path(&joiner)?;
        let c_tok = c_path(&tokens)?;
        let c_bpe = c_path(&bpe_vocab)?;
        let c_hw_file = c_path(&hw_file)?;
        let c_provider = CString::new("cpu")?;
        let c_model_type = CString::new("nemo_transducer")?;
        let c_modeling_unit = CString::new("bpe")?;
        let c_decoding = CString::new("modified_beam_search")?;
        let label = model_dir
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "parakeet-tdt-0.6b-v3-int8".to_string());

        Self::init_with_config(dll_path, label, true, Some(hw_file), || {
            let mut cfg: OfflineRecognizerConfig = unsafe { std::mem::zeroed() };
            cfg.feat_config.sample_rate = 16_000;
            cfg.feat_config.feature_dim = 80;
            cfg.model_config.transducer.encoder = c_enc.as_ptr();
            cfg.model_config.transducer.decoder = c_dec.as_ptr();
            cfg.model_config.transducer.joiner = c_join.as_ptr();
            cfg.model_config.tokens = c_tok.as_ptr();
            cfg.model_config.num_threads = threads.clamp(2, 8);
            cfg.model_config.debug = 0;
            cfg.model_config.provider = c_provider.as_ptr();
            cfg.model_config.model_type = c_model_type.as_ptr();
            cfg.model_config.modeling_unit = c_modeling_unit.as_ptr();
            cfg.model_config.bpe_vocab = c_bpe.as_ptr();
            cfg.decoding_method = c_decoding.as_ptr();
            cfg.max_active_paths = 4;
            cfg.hotwords_file = c_hw_file.as_ptr();
            cfg.hotwords_score = hotwords_score;
            Ok(cfg)
        })
    }

    pub fn load_sense_voice(
        dll_path: &Path,
        model_dir: &Path,
        threads: i32,
        lang: &str,
    ) -> Result<Self> {
        let model = model_dir.join("model.int8.onnx");
        let tokens = model_dir.join("tokens.txt");
        for req in [&model, &tokens] {
            if !req.is_file() {
                bail!("Arquivo SenseVoice ausente: {}", req.display());
            }
        }
        let c_model = c_path(&model)?;
        let c_tok = c_path(&tokens)?;
        let c_lang = CString::new(if lang.trim().is_empty() { "auto" } else { lang.trim() })?;
        let c_provider = CString::new("cpu")?;
        let c_decoding = CString::new("greedy_search")?;
        let label = model_dir
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "sense-voice-int8".to_string());

        Self::init_with_config(dll_path, label, false, None, || {
            let mut cfg: OfflineRecognizerConfig = unsafe { std::mem::zeroed() };
            cfg.feat_config.sample_rate = 16_000;
            cfg.feat_config.feature_dim = 80;
            cfg.model_config.sense_voice.model = c_model.as_ptr();
            cfg.model_config.sense_voice.language = c_lang.as_ptr();
            cfg.model_config.sense_voice.use_itn = 1;
            cfg.model_config.tokens = c_tok.as_ptr();
            cfg.model_config.num_threads = threads.clamp(2, 8);
            cfg.model_config.debug = 0;
            cfg.model_config.provider = c_provider.as_ptr();
            cfg.decoding_method = c_decoding.as_ptr();
            Ok(cfg)
        })
    }

    pub fn load_omnilingual(dll_path: &Path, model_dir: &Path, threads: i32) -> Result<Self> {
        let model = model_dir.join("model.int8.onnx");
        let tokens = model_dir.join("tokens.txt");
        for req in [&model, &tokens] {
            if !req.is_file() {
                bail!("Arquivo Omnilingual ausente: {}", req.display());
            }
        }
        let c_model = c_path(&model)?;
        let c_tok = c_path(&tokens)?;
        let c_provider = CString::new("cpu")?;
        let c_decoding = CString::new("greedy_search")?;
        let label = model_dir
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "omnilingual-300m-ctc-int8".to_string());

        Self::init_with_config(dll_path, label, false, None, || {
            let mut cfg: OfflineRecognizerConfig = unsafe { std::mem::zeroed() };
            cfg.feat_config.sample_rate = 16_000;
            cfg.feat_config.feature_dim = 80;
            cfg.model_config.omnilingual.model = c_model.as_ptr();
            cfg.model_config.tokens = c_tok.as_ptr();
            cfg.model_config.num_threads = threads.clamp(2, 8);
            cfg.model_config.debug = 0;
            cfg.model_config.provider = c_provider.as_ptr();
            cfg.decoding_method = c_decoding.as_ptr();
            Ok(cfg)
        })
    }

    pub fn transcribe_wav(&self, wav_path: &Path, hotwords: &[String]) -> Result<String> {
        let mut reader = hound::WavReader::open(wav_path)
            .with_context(|| format!("Falha ao abrir WAV {}", wav_path.display()))?;
        let spec = reader.spec();
        let channels = spec.channels.max(1) as usize;
        let sample_rate = spec.sample_rate as i32;

        let raw_samples: Vec<f32> = match spec.sample_format {
            hound::SampleFormat::Int => {
                let scale = match spec.bits_per_sample {
                    8 => i8::MAX as f32,
                    16 => i16::MAX as f32,
                    24 => 8_388_607.0,
                    _ => i32::MAX as f32,
                };
                reader
                    .samples::<i32>()
                    .filter_map(|s| s.ok())
                    .map(|s| (s as f32 / scale).clamp(-1.0, 1.0))
                    .collect()
            }
            hound::SampleFormat::Float => reader
                .samples::<f32>()
                .filter_map(|s| s.ok())
                .map(|s| s.clamp(-1.0, 1.0))
                .collect(),
        };
        if raw_samples.is_empty() {
            return Ok(String::new());
        }
        let mono: Vec<f32> = if channels > 1 {
            raw_samples
                .chunks(channels)
                .map(|c| c.iter().sum::<f32>() / c.len() as f32)
                .collect()
        } else {
            raw_samples
        };

        let stream = if self.supports_hotwords {
            let hw_joined = sanitize_parakeet_hotwords(hotwords, 60);
            if !hw_joined.is_empty() {
                if let Some(create_hw) = self.fn_create_stream_with_hotwords {
                    let c_hw = CString::new(hw_joined.join("\n"))?;
                    let st = unsafe { create_hw(self.recognizer, c_hw.as_ptr()) };
                    if st.is_null() {
                        unsafe { (self.fn_create_stream)(self.recognizer) }
                    } else {
                        st
                    }
                } else {
                    unsafe { (self.fn_create_stream)(self.recognizer) }
                }
            } else {
                unsafe { (self.fn_create_stream)(self.recognizer) }
            }
        } else {
            unsafe { (self.fn_create_stream)(self.recognizer) }
        };
        if stream.is_null() {
            bail!("SherpaOnnxCreateOfflineStream retornou NULL");
        }

        let json_ptr = unsafe {
            (self.fn_accept_waveform)(stream, sample_rate, mono.as_ptr(), mono.len() as i32);
            (self.fn_decode_stream)(self.recognizer, stream);
            (self.fn_get_result_json)(stream)
        };
        if json_ptr.is_null() {
            unsafe {
                (self.fn_destroy_stream)(stream);
            }
            return Ok(String::new());
        }

        let json_str = unsafe { CStr::from_ptr(json_ptr).to_string_lossy().into_owned() };
        unsafe {
            (self.fn_destroy_result_json)(json_ptr);
            (self.fn_destroy_stream)(stream);
        }

        let text = match serde_json::from_str::<SherpaResultJson>(&json_str) {
            Ok(parsed) => parsed.text.trim().to_string(),
            Err(_) => String::new(),
        };
        Ok(text)
    }
}
