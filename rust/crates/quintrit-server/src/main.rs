//! The `quintrit-server` binary: reads the command line, loads one model and serves it until Ctrl+C.

use quintrit_runtime::{InferenceEngine, TernaryKernelType};
use quintrit_server::{Server, ServerConfig, ThinkingMode};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = r#"
Quintrit HTTP server (`quintrit-server`): one model behind a subset of the OpenAI API.

USAGE:
    quintrit-server --model <PATH> [OPTIONS]

OPTIONS:
    --model <PATH>            GGUF model file (*.gguf), or a directory that holds ggml-model-i2_s.gguf (required)
    --host <ADDRESS>          Address to listen on (default: 127.0.0.1, this machine only; 0.0.0.0 accepts
                              connections from the network, then also set an API key)
    --port <PORT>             TCP port (default: 8080; 0 takes a free port)
    --api-key <KEY>           Require `Authorization: Bearer <KEY>` on every /v1 request (default: the environment
                              variable QUINTRIT_API_KEY; without a key every request is accepted)
    --cors-origin <ORIGIN>    Allow browser pages of ORIGIN, such as http://localhost:3000, to call the API; `*` allows
                              every origin; can be repeated (default: no cross-origin access)
    --model-id <NAME>         Name of the model in the API (default: the file name without its extension, or the name of
                              the directory for files named ggml-model*)
    --max-queue <N>           Requests that may wait while one is processed (default: 32)
    --max-body-bytes <N>      Maximum accepted HTTP request body size in bytes (default: 16777216)
    --default-max-tokens <N>  Token limit of a request that names none (default: 512)
    --thinking <MODE>         Default reasoning (<think>) policy when a request omits it: auto, on or off (default: auto)
    --threads <N>             Number of worker threads (default: CPU cores)
    --kernel <KERNEL>         Target ternary GEMV kernel implementation:
                              - quintrit:      Quintrit 1.60 bpw Velurex 32-row tiled activation LUT (default)
                              - quintrit_512: Quintrit 1.60 bpw 64-row tiled activation LUT on AVX-512
    --device <DEVICE>         Where the model runs (default: cpu):
                              - cpu:       the CPU kernels above
                              - cuda[:N]:  NVIDIA GPU N (default 0; compute capability 8.0 or newer; build with
                                           `--features cuda`). Defaults to fast mode; pass `--exact` for bit-identical CPU parity.
    --exact                   On the GPU, use bit-identical reference kernels matching the CPU path instead of fast mode
    --context <N>             Context window in tokens on the GPU (default 4096, at most 7936)
    -h, --help                Print this help information
"#;

/// The environment variable that holds the API key when `--api-key` is absent.
const API_KEY_VARIABLE: &str = "QUINTRIT_API_KEY";

#[derive(Debug)]
struct Options {
    model: PathBuf,
    host: String,
    port: u16,
    api_key: Option<String>,
    cors_origins: Vec<String>,
    model_id: Option<String>,
    max_queue: usize,
    max_body_bytes: usize,
    default_max_tokens: usize,
    default_thinking: ThinkingMode,
    threads: usize,
    kernel: TernaryKernelType,
    gpu: Option<usize>,
    exact: bool,
    context: Option<usize>,
}

/// Parses the arguments; `Ok(None)` asks for the help text. `environment_key` is the value of [`API_KEY_VARIABLE`].
fn parse(args: impl IntoIterator<Item = String>, environment_key: Option<String>) -> Result<Option<Options>, String> {
    let defaults = ServerConfig::default();
    let mut model = None;
    let mut options = Options {
        model: PathBuf::new(),
        host: "127.0.0.1".to_string(),
        port: 8080,
        api_key: environment_key.filter(|k| !k.is_empty()),
        cors_origins: Vec::new(),
        model_id: None,
        max_queue: defaults.max_queue,
        max_body_bytes: defaults.max_body_bytes,
        default_max_tokens: defaults.default_max_tokens,
        default_thinking: defaults.default_thinking,
        threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4),
        kernel: TernaryKernelType::QuintritLut,
        gpu: None,
        exact: false,
        context: None,
    };
    let mut args = args.into_iter();
    while let Some(option) = args.next() {
        if matches!(option.as_str(), "-h" | "--help") {
            return Ok(None);
        }
        let mut value = || args.next().ok_or_else(|| format!("{option} needs a value"));
        match option.as_str() {
            "--model" => model = Some(PathBuf::from(value()?)),
            "--host" => options.host = value()?,
            "--port" => options.port = integer(&option, &value()?)?,
            "--api-key" => {
                let key = value()?;
                // An empty key is most likely an unset shell variable; running without a check would be a surprise.
                if key.is_empty() {
                    return Err("--api-key must not be empty".to_string());
                }
                options.api_key = Some(key);
            }
            "--cors-origin" => options.cors_origins.push(value()?),
            "--model-id" => options.model_id = Some(value()?),
            "--max-queue" => options.max_queue = integer(&option, &value()?)?,
            "--max-body-bytes" => options.max_body_bytes = positive(&option, &value()?)?,
            "--default-max-tokens" => options.default_max_tokens = positive(&option, &value()?)?,
            "--thinking" => {
                options.default_thinking = match value()?.to_ascii_lowercase().as_str() {
                    "auto" => ThinkingMode::Auto,
                    "on" => ThinkingMode::On,
                    "off" => ThinkingMode::Off,
                    other => return Err(format!("unknown thinking mode '{other}': use auto, on or off")),
                }
            }
            "--threads" => options.threads = positive(&option, &value()?)?,
            "--context" => options.context = Some(positive(&option, &value()?)?),
            "--exact" => options.exact = true,
            "--kernel" => {
                options.kernel = match value()?.to_ascii_lowercase().as_str() {
                    "quintrit" | "velurex" => TernaryKernelType::QuintritLut,
                    "quintrit_512" | "velurex_512" | "quintrit_avx512" | "avx512" => {
                        TernaryKernelType::QuintritLutAVX512
                    }
                    other => return Err(format!("unknown kernel '{other}': use quintrit or quintrit_512")),
                }
            }
            "--device" => {
                let device = value()?.to_ascii_lowercase();
                let invalid = || format!("unknown device '{device}': use cpu, cuda or cuda:<N>");
                options.gpu = match device.as_str() {
                    "cpu" => None,
                    "cuda" => Some(0),
                    other => {
                        let ordinal = other.strip_prefix("cuda:").ok_or_else(invalid)?;
                        Some(ordinal.parse().map_err(|_| invalid())?)
                    }
                }
            }
            other => return Err(format!("unknown option: {other}")),
        }
    }
    options.model = model.ok_or("--model is required")?;
    Ok(Some(options))
}

fn integer<T: std::str::FromStr>(option: &str, value: &str) -> Result<T, String> {
    value.parse().map_err(|_| format!("{option}: '{value}' is not a valid number"))
}

fn positive(option: &str, value: &str) -> Result<usize, String> {
    match integer(option, value)? {
        0 => Err(format!("{option} must be at least 1")),
        n => Ok(n),
    }
}

/// The model file behind `path`: a directory stands for the `ggml-model-i2_s.gguf` in it.
fn model_file(path: &Path) -> Result<PathBuf, String> {
    if path.is_dir() {
        let candidate = path.join("ggml-model-i2_s.gguf");
        return if candidate.is_file() {
            Ok(candidate)
        } else {
            Err(format!("the directory {} holds no ggml-model-i2_s.gguf", path.display()))
        };
    }
    if path.is_file() { Ok(path.to_path_buf()) } else { Err(format!("model file not found: {}", path.display())) }
}

/// The name of a model without `--model-id`: the file name without its extension, or, for the generic names
/// `ggml-model*`, the name of the directory that holds the file.
fn default_model_id(file: &Path) -> String {
    let stem = file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    if stem.starts_with("ggml-model") {
        // A relative path such as `ggml-model-i2_s.gguf` has no directory name before it is made absolute.
        let absolute = std::path::absolute(file).unwrap_or_else(|_| file.to_path_buf());
        if let Some(directory) = absolute.parent().and_then(Path::file_name) {
            return directory.to_string_lossy().into_owned();
        }
    }
    if stem.is_empty() { "quintrit".to_string() } else { stem }
}

fn load(
    file: &Path,
    threads: usize,
    kernel: TernaryKernelType,
    gpu: Option<usize>,
    exact: bool,
    context: Option<usize>,
) -> Result<InferenceEngine, String> {
    let engine = match gpu {
        None => InferenceEngine::load_from_gguf(file, threads, Some(kernel)),
        #[cfg(feature = "cuda")]
        Some(ordinal) => {
            let mode = if exact { quintrit_runtime::GpuMode::Exact } else { quintrit_runtime::GpuMode::Fast };
            InferenceEngine::load_from_gguf_on_gpu_with_mode(file, ordinal, context, mode)
        }
        #[cfg(not(feature = "cuda"))]
        Some(_) => {
            let _ = (context, exact);
            Err("this build of `quintrit-server` has no GPU support; rebuild with `--features cuda`".to_string())
        }
    }?;
    match engine.gpu_device_name() {
        Some(name) => println!("  Device:          {name} (CUDA, {})", if exact { "exact" } else { "fast" }),
        None => println!("  Device:          CPU, {threads} threads, kernel {kernel:?}"),
    }
    println!("  Context window:  {} tokens", engine.context_length());
    Ok(engine)
}

/// Completes on Ctrl+C (and, on Unix, on SIGTERM).
async fn signal() {
    let interrupt = async {
        if tokio::signal::ctrl_c().await.is_err() {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        match signal(SignalKind::terminate()) {
            Ok(mut terminate) => tokio::select! {
                () = interrupt => {}
                _ = terminate.recv() => {}
            },
            Err(_) => interrupt.await,
        }
    }
    #[cfg(not(unix))]
    interrupt.await;
}

/// The first signal starts the orderly end, a second one ends the process at once.
async fn shutdown_requested() {
    signal().await;
    println!("\n==> Shutting down (press Ctrl+C again to exit at once)");
    tokio::spawn(async {
        signal().await;
        std::process::exit(130);
    });
}

fn run(options: Options) -> Result<(), String> {
    let file = model_file(&options.model)?;
    let model_id = options.model_id.clone().unwrap_or_else(|| default_model_id(&file));

    // The port is taken before the model is loaded, so that an occupied one is reported at once.
    let listener = TcpListener::bind((options.host.as_str(), options.port))
        .map_err(|e| format!("cannot listen on {}:{}: {e}", options.host, options.port))?;
    let address = listener.local_addr().map_err(|e| e.to_string())?;

    println!("===============================================================================");
    println!("  Quintrit HTTP server (`quintrit-server`)");
    println!("===============================================================================");
    println!("  Model path:      {}", file.display());
    println!("  Model id:        {model_id}");
    if options.context.is_some() && options.gpu.is_none() {
        println!("  Note:            --context applies to the GPU only; the CPU uses the context of the model");
    }

    let config = ServerConfig {
        model_id,
        api_key: options.api_key.clone(),
        cors_origins: options.cors_origins.clone(),
        max_queue: options.max_queue,
        default_max_tokens: options.default_max_tokens,
        max_body_bytes: options.max_body_bytes,
        default_thinking: options.default_thinking,
    };
    let Options { threads, kernel, gpu, exact, context, .. } = options;
    let server = Server::start(config, move || {
        load(&file, threads, kernel, gpu, exact, context).map_err(|e| format!("failed to load the model: {e}"))
    })?;

    println!("  API key:         {}", if options.api_key.is_some() { "required" } else { "not required" });
    if !options.cors_origins.is_empty() {
        println!("  CORS origins:    {}", options.cors_origins.join(", "));
    }
    println!("===============================================================================");
    if !address.ip().is_loopback() && options.api_key.is_none() {
        eprintln!(
            "WARNING: listening on {address} without an API key: anyone who can reach this address can use the model.\n\
             WARNING: set --api-key (or {API_KEY_VARIABLE}), or listen on 127.0.0.1."
        );
    }

    let runtime = tokio::runtime::Builder::new_multi_thread()
        // The model computes on threads of its own; these only move bytes.
        .worker_threads(2)
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?;
    runtime.block_on(async {
        listener.set_nonblocking(true).map_err(|e| e.to_string())?;
        let listener = tokio::net::TcpListener::from_std(listener).map_err(|e| e.to_string())?;
        println!("==> Listening on http://{address} (press Ctrl+C to stop)");
        server.serve(listener, shutdown_requested()).await.map_err(|e| e.to_string())
    })
}

fn main() -> ExitCode {
    // Loading progress is reported; the library is silent by default.
    quintrit_runtime::set_verbose(true);
    let options = match parse(std::env::args().skip(1), std::env::var(API_KEY_VARIABLE).ok()) {
        Ok(Some(options)) => options,
        Ok(None) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(error) => {
            eprintln!("Error: {error}\nRun `quintrit-server --help` for the options.");
            return ExitCode::from(2);
        }
    };
    match run(options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Error: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(args: &[&str], key: Option<&str>) -> Result<Option<Options>, String> {
        parse(args.iter().map(|a| a.to_string()), key.map(str::to_string))
    }

    #[test]
    fn defaults() {
        let o = options(&["--model", "m.gguf"], None).unwrap().unwrap();
        assert_eq!((o.host.as_str(), o.port), ("127.0.0.1", 8080));
        assert_eq!((o.max_queue, o.max_body_bytes, o.default_max_tokens), (32, 16 << 20, 512));
        assert_eq!(o.default_thinking, ThinkingMode::Auto);
        assert!(o.api_key.is_none() && o.cors_origins.is_empty() && o.model_id.is_none());
        assert!(o.gpu.is_none() && !o.exact && o.context.is_none() && o.threads >= 1);
        assert_eq!(o.kernel, TernaryKernelType::QuintritLut);
    }

    #[test]
    fn every_option() {
        let o = options(
            &[
                "--model", "m", "--host", "0.0.0.0", "--port", "0", "--api-key", "k", "--cors-origin", "a",
                "--cors-origin", "b", "--model-id", "id", "--max-queue", "0", "--max-body-bytes", "4096",
                "--default-max-tokens", "7", "--thinking", "on", "--threads", "3", "--kernel", "avx512",
                "--device", "cuda:2", "--exact", "--context", "100",
            ],
            Some("from-environment"),
        )
        .unwrap()
        .unwrap();
        assert_eq!((o.host.as_str(), o.port, o.api_key.as_deref()), ("0.0.0.0", 0, Some("k")));
        assert_eq!(o.cors_origins, ["a", "b"]);
        assert_eq!(
            (o.model_id.as_deref(), o.max_queue, o.max_body_bytes, o.default_max_tokens, o.default_thinking),
            (Some("id"), 0, 4096, 7, ThinkingMode::On)
        );
        assert_eq!((o.threads, o.kernel, o.gpu, o.exact, o.context), (3, TernaryKernelType::QuintritLutAVX512, Some(2), true, Some(100)));
        assert_eq!(options(&["--model", "m", "--device", "cuda"], None).unwrap().unwrap().gpu, Some(0));
    }

    #[test]
    fn the_key_of_the_environment() {
        let key = |env| options(&["--model", "m"], env).unwrap().unwrap().api_key;
        assert_eq!(key(Some("secret")).as_deref(), Some("secret"));
        assert_eq!(key(Some("")), None);
    }

    #[test]
    fn mistakes_are_reported() {
        assert!(options(&["--help"], None).unwrap().is_none());
        for bad in [
            &[][..],
            &["--model"],
            &["--model", "m", "--port", "70000"],
            &["--model", "m", "--api-key", ""],
            &["--model", "m", "--threads", "0"],
            &["--model", "m", "--default-max-tokens", "0"],
            &["--model", "m", "--max-queue", "-1"],
            &["--model", "m", "--max-body-bytes", "0"],
            &["--model", "m", "--thinking", "maybe"],
            &["--model", "m", "--kernel", "mad"],
            &["--model", "m", "--device", "cudaa"],
            &["--model", "m", "--device", "cuda:x"],
            &["--model", "m", "--surprise"],
        ] {
            assert!(options(bad, None).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn model_ids() {
        let id = |p: &str| default_model_id(Path::new(p));
        assert_eq!(id("models/Ternary-Bonsai-1.7B/Ternary-Bonsai-1.7B-Q2_0.gguf"), "Ternary-Bonsai-1.7B-Q2_0");
        assert_eq!(id("models/bitnet-b1.58-2B-4T/ggml-model-i2_s.gguf"), "bitnet-b1.58-2B-4T");
        assert_eq!(id("model.gguf"), "model");
        let here = std::env::current_dir().unwrap();
        assert_eq!(id("ggml-model-i2_s.gguf"), here.file_name().unwrap().to_string_lossy());
    }
}
