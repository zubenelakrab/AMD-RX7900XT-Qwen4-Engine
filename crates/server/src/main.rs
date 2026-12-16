//! amd-engine-server: the engine behind an OpenAI-compatible endpoint.
//!
//! `amd-engine-server --help` prints the options (`args::USAGE`); an argument the server does not know
//! is refused.
//!
//! `--margins` takes three numbers with `--spec 3` (TODO S2). `--suffix K` (TODO C3): a round whose last
//! K ≥ 3 tokens occurred earlier in the sequence verifies the tokens that followed instead of MTP drafts;
//! `--suffix auto` (TODO C4, the default) by region: never in thinking, from 8 matched tokens in answer
//! text, from 6 inside a tool call; `--no-suffix` = MTP drafts only. With `auto`, MTP rounds inside a tool
//! call draft 3 and verify them by margins 0.5,1,2 (TODO Z6); `--call-margins a,b,c` sets others,
//! `--no-call-margins` keeps the request's depth there too.
//!
//! `--prefill` (TODO F7): the number format of the prompt pass. `f16` (the default since 2026-12-09) = one
//! product on f16 operands per multiply; `split` = operands in two f16 parts (the default before, about
//! 1.4× slower on a cold prompt); `dense` = single f16 for the dense products only. `PF_F16` in the
//! environment overrides it.
//!
//! `--round-log FILE` (TODO B6): append one JSON line per generation round (draft source, drafts made /
//! verified / accepted, their margins, certain rejection by the draft shortlist, draft / verify / round
//! ms) to FILE.
//!
//! `--mmproj FILE` (TODO V): image input. `image_url` parts (data: URIs, base64) are encoded by the vision
//! tower of FILE into 8 … 4096 embeddings each (`--image-min-tokens` / `--image-max-tokens`, both 1024 by
//! default as on the llama.cpp route). Without it nothing of vision is built and an image part is refused.
//! `--vision-reserve MIB` (TODO V11): the tower's weights (849 MiB) go on the card as far as the device
//! heap, after the model is loaded, has more than MIB free (at least 256); the rest is copied from host
//! memory for every image that is encoded. A value above the free heap keeps all of them in host memory.
//!
//! The model (`--model`, `AMD_ENGINE_MODEL`, or the places `gguf::locate` looks in) is opened at start for the
//! tokenizer and the chat template; it is loaded into VRAM by the first chat request, and only if the
//! card has room (the same budget check as every engine run). Nothing touches the GPU before that.

mod args;

use server::api::{App, router};
use server::engine_worker::{self, Options};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

fn apply_rx7900xt_preset() {
    const DEFAULTS: [(&str, &str); 39] = [
        ("AMD_ENGINE_MVR_IQ_FAST", "1"),
        ("AMD_ENGINE_MVR_IQ_FUSED_GU", "1"),
        ("AMD_ENGINE_MVR_IQ_DEDUP", "1"),
        ("AMD_ENGINE_MVR_IQ_OVERLAP_GU", "2"),
        ("MVR_IQ_RPG_2048", "16"),
        ("MVR_IQ_RPG_512", "96"),
        ("AMD_ENGINE_MVR_Q4K_GU", "1"),
        ("AMD_ENGINE_HC_UP_Q8_FAST", "1"),
        ("HC_UP_PASSES", "2"),
        ("AMD_ENGINE_HC_DOWN_FAST", "1"),
        ("HC_DOWN_RPG", "4"),
        ("AMD_ENGINE_MVD_Q6_K", "1"),
        ("MVD6_RPG", "64"),
        ("MVD6_RPG_1", "16"),
        ("AMD_ENGINE_MVD_Q4_K", "1"),
        ("AMD_ENGINE_MVD_IQ4_XS", "1"),
        ("AMD_ENGINE_MVD_Q5_K_4096", "1"),
        ("MVD_RPG", "76"),
        ("MVD_D2048_RPG", "76"),
        ("MVD_D2048_8K_RPG", "52"),
        ("MVD_D4096_RPG", "14"),
        ("AMD_ENGINE_MVD_BF16", "1"),
        ("AMD_ENGINE_MVD_Q8_GU", "1"),
        ("MVD_Q8_GU_RPG", "8"),
        ("AMD_ENGINE_MVD_Q8_512", "1"),
        ("AMD_ENGINE_GDN_FAST", "1"),
        ("AMD_ENGINE_MTP_EH_COLS", "1"),
        ("AMD_ENGINE_MOE_ROUTE_FAST", "1"),
        ("AMD_ENGINE_MOE_ROUTE_SG", "1"),
        ("AMD_ENGINE_MOE_COMBINE_FAST", "1"),
        ("AMD_ENGINE_DENSE_VLPR", "1"),
        ("AMD_ENGINE_MV_DECODE_ONCE", "1"),
        ("ATTN_SPARSE_AHEAD", "4"),
        ("ATTN_SPARSE_WG", "256"),
        ("AMD_ENGINE_ADAPT_MTP", "1"),
        ("AMD_ENGINE_PLE_POPULATE", "1"),
        ("PF_MAX_TOK", "2048"),
        ("PF_EXP_AHEAD", "2"),
        ("PF_EXP_WAHEAD", "1"),
    ];
    for (k, v) in DEFAULTS {
        if std::env::var_os(k).is_none() {
            // SAFETY: invoked at process startup before spawning any worker or async runtime thread.
            unsafe { std::env::set_var(k, v) };
        }
    }
    eprintln!("amd-engine: RX 7900 XT (84-CU Navi 31) kernel preset active");
}

fn die(msg: String) -> ! {
    eprintln!("amd-engine-server: {msg}");
    std::process::exit(2)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    match args::check(&a).unwrap_or_else(|e| die(e)) {
        args::Early::Help => return print!("{}", args::USAGE),
        args::Early::Version => return println!("amd-engine-server {}", env!("CARGO_PKG_VERSION")),
        args::Early::ListDevices => {
            let all = gpu::devices().unwrap_or_else(|e| die(e.to_string()));
            return all.iter().for_each(|d| println!("{d}"));
        }
        args::Early::Serve => {}
    }
    let arg = |k: &str| {
        a.iter().position(|x| x == k).map(|i| {
            a.get(i + 1)
                .cloned()
                .unwrap_or_else(|| die(format!("{k} needs a value")))
        })
    };
    let parsed = |k: &str, d: &str| arg(k).unwrap_or_else(|| d.to_string());
    if let Some(d) = arg("--device") {
        gpu::select_device(&d);
    }
    let rx7900xt = if a.iter().any(|x| x == "--no-rx7900xt") {
        false
    } else if a.iter().any(|x| x == "--rx7900xt") {
        true
    } else {
        match std::env::var("AMD_ENGINE_RX7900XT").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            _ => gpu::selected_is_rx7900xt(),
        }
    };
    if rx7900xt {
        apply_rx7900xt_preset();
    }
    args::check_prefill_chunk().unwrap_or_else(|e| die(e));
    let mut opt = Options::serving();
    opt.ctx = match parsed("--ctx", "131072").parse::<u32>() {
        Ok(c) if (16384..=524288).contains(&c) && c.is_multiple_of(4096) => c,
        _ => die(format!("--ctx {}: multiple of 4096 in 16384..=524288", parsed("--ctx", "131072"))),
    };
    opt.kv_q8 = match parsed("--kv", if opt.ctx > 65536 { "q8" } else { "f16" }).as_str() {
        "q8" => true,
        "f16" => false,
        o => die(format!("--kv {o}: q8 or f16")),
    };
    let dflash2_path = arg("--dflash2")
        .or_else(|| std::env::var("AMD_ENGINE_DFLASH2").ok().filter(|s| !s.is_empty()));
    if let Some(p) = dflash2_path {
        let pb = std::path::PathBuf::from(&p);
        if !pb.is_file() {
            die(format!("--dflash2 {p}: file not found"));
        }
        opt.dflash2 = Some(pb);
    }
    if let Some(c) = arg("--dflash2-min-conf") {
        let v: f32 = c
            .parse()
            .ok()
            .filter(|&x| (0.0..=1.0).contains(&x))
            .unwrap_or_else(|| die(format!("--dflash2-min-conf {c}: float in 0..=1")));
        // SAFETY: invoked at process startup before spawning any worker or async runtime thread.
        unsafe { std::env::set_var("AMD_ENGINE_DFLASH2_MIN_CONF", v.to_string()) };
    }
    let max_spec = engine::decode::MAX_COLS - 1;
    let default_spec = if opt.dflash2.is_some() { "7" } else { "2" };
    let n: usize = match parsed("--spec", default_spec).parse() {
        Ok(d) if d <= max_spec => d,
        _ => die(format!("--spec: 0 to {max_spec}")),
    };
    // margins: N thresholds gate N drafts; a count that does not match the depth is ignored
    let mut margins = if n == 2 { opt.depth.margins() } else { None };
    if a.iter().any(|x| x == "--no-margins") {
        margins = None;
    } else if let Some(m) = arg("--margins") {
        let v: Vec<f32> = m.split(',').filter_map(|x| x.parse().ok()).collect();
        if !(2..=max_spec).contains(&v.len()) {
            die(format!("--margins {m}: 2 to {max_spec} numbers, e.g. 0.5,1"));
        }
        margins = Some(v);
    }
    opt.depth = engine::spec::Depth::from_parts(n, margins.as_deref());
    // `auto` (the default since TODO C4) and `hybrid[:K]` (K-289) need the marker ids once the model opens.
    // CLI `--no-suffix` / `--suffix` override `AMD_ENGINE_SUFFIX`; unset keeps stock `sc117` (`auto`).
    let suffix_spec = if a.iter().any(|x| x == "--no-suffix") {
        engine::spec::suffix::SuffixSpec::Off
    } else {
        let raw = arg("--suffix")
            .or_else(|| std::env::var("AMD_ENGINE_SUFFIX").ok().filter(|s| !s.is_empty()))
            .unwrap_or_else(|| "auto".into());
        engine::spec::suffix::SuffixSpec::parse(&raw).unwrap_or_else(|e| die(e))
    };
    if let engine::spec::suffix::SuffixSpec::Uniform(k) = suffix_spec {
        opt.suffix = Some(engine::spec::suffix::SuffixPolicy::uniform(k));
    }
    opt.shortlist = parsed("--shortlist", "40960")
        .parse()
        .unwrap_or_else(|_| die("--shortlist: a number".into()));
    let draft_vocab_spec = arg("--draft-vocab")
        .or_else(|| std::env::var("AMD_ENGINE_DRAFT_VOCAB").ok())
        .filter(|s| !s.is_empty());
    if let Some(spec) = draft_vocab_spec {
        opt.draft_vocab = match spec.as_str() {
            "stock" => None,
            "q4x-pl" => Some(server::engine_worker::DraftVocab::Q4xPl),
            "bpe-code" => Some(server::engine_worker::DraftVocab::BpeCode),
            path => {
                let raw = std::fs::read(path)
                    .unwrap_or_else(|e| die(format!("--draft-vocab {path}: {e}")));
                let ids = engine::spec::parse_draft_vocab_bytes(&raw)
                    .unwrap_or_else(|e| die(format!("--draft-vocab {path}: {e}")));
                Some(server::engine_worker::DraftVocab::Custom {
                    path: path.to_string(),
                    ids,
                })
            }
        };
    }
    let prefix_cache_spec = arg("--prefix-cache-mb")
        .or_else(|| std::env::var("AMD_ENGINE_PREFIX_CACHE_MB").ok())
        .filter(|s| !s.is_empty());
    if let Some(s) = prefix_cache_spec {
        let mib: u64 = s
            .parse()
            .unwrap_or_else(|_| die("--prefix-cache-mb: MiB (0 or 256..=131072)".into()));
        if mib != 0 && !(256..=131072).contains(&mib) {
            die("--prefix-cache-mb: 0 (off) or 256..=131072 MiB".into());
        }
        opt.prefix_cache_mb = mib;
    }
    opt.idle = arg("--idle-unload").map(|s| {
        Duration::from_secs(
            s.parse()
                .unwrap_or_else(|_| die("--idle-unload: seconds".into())),
        )
    });
    opt.round_log = arg("--round-log").map(std::path::PathBuf::from);
    let format = parsed("--prefill", "f16");
    engine::decode::set_prefill_format(
        engine::decode::PrefillFormat::parse(&format)
            .unwrap_or_else(|| die(format!("--prefill {format}: f16, dense or split"))),
    );
    // image input (TODO V7): the tower's file, and the tokens per image (the llama.cpp route's setting)
    let tokens = |flag: &str| -> u32 {
        parsed(flag, "1024")
            .parse()
            .ok()
            .filter(|n| (vision::MIN_TOKENS..=vision::MAX_TOKENS).contains(n))
            .unwrap_or_else(|| die(format!("{flag}: a number from 8 to 4096")))
    };
    let (image_min, image_max) = (tokens("--image-min-tokens"), tokens("--image-max-tokens"));
    if image_min > image_max {
        die("--image-min-tokens is above --image-max-tokens".into());
    }
    // The tower is built for the largest image whose scratch fits the prefill scratch it borrows: more
    // than --image-max-tokens, which an upscaled image can pass (see `VisionApi::cap`).
    let mut image_cap = 0;
    opt.vision = arg("--mmproj").map(|p| {
        let m = model::gguf::Model::open(&p).unwrap_or_else(|e| die(format!("cannot open {p}: {e}")));
        let cfg = vision::Config::from_gguf(&m).unwrap_or_else(|e| die(e.to_string()));
        let room = engine::decode::Decoder::prefill_plan_bytes(opt.ctx);
        let fits = |t: u32| engine::vit::work_bytes(&m, &cfg, t, engine::vit::Home::Stream) <= room;
        image_cap = (1..=vision::MAX_TOKENS / 64).rev().map(|k| 64 * k).find(|&t| fits(t)).unwrap_or(0);
        if image_cap < image_max {
            die(format!(
                "--image-max-tokens {image_max}: the prefill scratch ({} MiB) has room for images of {image_cap} tokens",
                room >> 20
            ));
        }
        server::tower::VisionOptions {
            mmproj: p.into(),
            max_tokens: image_cap,
            reserve: parsed("--vision-reserve", "256")
                .parse::<u64>()
                .ok()
                .filter(|&mib| mib <= 1 << 20)
                .unwrap_or_else(|| die("--vision-reserve: MiB".into()))
                << 20,
        }
    });
    let addr = format!(
        "{}:{}",
        parsed("--host", "127.0.0.1"),
        parsed("--port", "8090")
    );

    let path = arg("--model").map_or_else(
        || model::gguf::locate::find_model().unwrap_or_else(|e| die(e)),
        std::path::PathBuf::from,
    );
    let w = Arc::new(
        model::Weights::open(&path)
            .unwrap_or_else(|e| die(format!("cannot open {}: {e}", path.display()))),
    );
    let mtp = model::verify::mtp_revision(&w.model, w.cfg.n_layer);
    if mtp != model::verify::MtpRevision::Update20261207 {
        eprintln!(
            "amd-engine-server: the MTP block of {} is the {}; the measured speeds need the update of 2026-12-07 (fewer drafts are accepted otherwise)",
            path.display(),
            mtp.name()
        );
    }
    match suffix_spec {
        engine::spec::suffix::SuffixSpec::Auto => {
            let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap_or_else(|e| die(e));
            let id = |s: &str| {
                tok.token_id(s)
                    .unwrap_or_else(|| die(format!("no token {s}")))
            };
            opt.suffix = Some(engine::spec::suffix::SuffixPolicy::auto([
                id("<think>"),
                id("</think>"),
                id("<tool_call>"),
                id("</tool_call>"),
            ]));
        }
        engine::spec::suffix::SuffixSpec::Hybrid(k_long) => {
            let tok = tokenizer::Tokenizer::from_gguf(&w.model).unwrap_or_else(|e| die(e));
            let id = |s: &str| {
                tok.token_id(s)
                    .unwrap_or_else(|| die(format!("no token {s}")))
            };
            opt.suffix = Some(engine::spec::suffix::SuffixPolicy::hybrid(
                [
                    id("<think>"),
                    id("</think>"),
                    id("<tool_call>"),
                    id("</tool_call>"),
                ],
                k_long,
            ));
        }
        engine::spec::suffix::SuffixSpec::Off | engine::spec::suffix::SuffixSpec::Uniform(_) => {}
    }
    if a.iter().any(|x| x == "--no-call-margins") {
        if let Some(p) = opt.suffix.as_mut() {
            p.call_depth = None;
        }
    } else if let Some(m) = arg("--call-margins") {
        let v: Vec<f32> = m.split(',').filter_map(|x| x.parse().ok()).collect();
        let (Some(p), &[a, b, c]) = (opt.suffix.as_mut(), v.as_slice()) else {
            die(format!(
                "--call-margins {m}: three numbers, and --suffix auto"
            ));
        };
        if p.marks.is_none() {
            die("--call-margins needs --suffix auto".into());
        }
        p.call_depth = Some(engine::spec::Depth::Margins3([a, b, c]));
    }
    let spec_adaptive = a.iter().any(|x| x == "--spec-adaptive")
        || std::env::var("AMD_ENGINE_SPEC_ADAPTIVE").as_deref() == Ok("1");
    if spec_adaptive {
        opt.depth = opt.depth.adaptive(true);
        if let Some(p) = opt.suffix.as_mut() {
            p.call_depth = p.call_depth.map(|d| d.adaptive(true));
        }
    }
    let draft_bridge = if a.iter().any(|x| x == "--no-draft-bridge") {
        false
    } else if a.iter().any(|x| x == "--draft-bridge") {
        true
    } else {
        std::env::var("AMD_ENGINE_DRAFT_BRIDGE").as_deref() == Ok("1")
    };
    if draft_bridge {
        if let Some(p) = opt.suffix.as_mut() {
            let mut bp = engine::spec::suffix::BridgePolicy::DEFAULT;
            if let Ok(v) = std::env::var("AMD_ENGINE_BRIDGE_MIN_K") {
                if let Ok(k) = v.parse::<usize>() {
                    if k >= engine::spec::suffix::KMIN {
                        bp.min_k[engine::spec::suffix::Region::Answer as usize] = Some(k);
                        bp.min_k[engine::spec::suffix::Region::Call as usize] = Some(k.min(6));
                    }
                }
            }
            if let Ok(v) = std::env::var("AMD_ENGINE_BRIDGE_MIN_EXT") {
                if let Ok(m) = v.parse::<usize>() {
                    if m >= 1 {
                        bp.min_ext = m;
                    }
                }
            }
            if let Ok(v) = std::env::var("AMD_ENGINE_BRIDGE_GAP") {
                bp.allow_gap = v != "0";
            }
            if let Ok(v) = std::env::var("AMD_ENGINE_BRIDGE_CORROBORATE") {
                bp.corroborate = v != "0";
            }
            p.bridge = Some(bp);
        }
    }
    let (tx, rx) = std::sync::mpsc::channel();
    let loaded = Arc::new(AtomicBool::new(false));
    let mut app =
        App::new(&w.model, opt.ctx as usize, tx, loaded.clone()).unwrap_or_else(|e| die(e));
    if let Some(v) = &opt.vision {
        let m = model::gguf::Model::open(&v.mmproj)
            .unwrap_or_else(|e| die(format!("cannot open {}: {e}", v.mmproj.display())));
        app.vision = Some(server::api::VisionApi {
            cfg: vision::Config::from_gguf(&m).unwrap_or_else(|e| die(e.to_string())),
            min_tokens: image_min,
            max_tokens: image_max,
            cap: image_cap,
        });
    }
    let exe = std::env::current_exe().ok();
    app.config = serde_json::json!({
        "mmproj": opt.vision.as_ref().map(|v| v.mmproj.display().to_string()),
        "image_tokens": opt.vision.as_ref().map(|_| [image_min, image_max, image_cap]),
        "mtp_block": mtp.name(),
        "kv": if opt.kv_q8 { "q8_0" } else { "f16" },
        "spec_depth": opt.depth.drafts(),
        "spec_adaptive": opt.depth.is_adaptive(),
        "sparse_decode_wg": engine::attn::sparse_decode_wg(),
        "margins": opt.depth.margins(),
        "suffix": opt.suffix.map(|p| p.min_k),
        "draft_bridge": opt.suffix.and_then(|p| p.bridge).map(|b| serde_json::json!({
            "min_k": b.min_k,
            "min_ext": b.min_ext,
            "reject_cooldown": b.reject_cooldown,
            "corroborate": b.corroborate,
            "allow_gap": b.allow_gap,
        })),
        "call_margins": opt.suffix.and_then(|p| p.call_depth).and_then(|d| d.margins()),
        "shortlist": opt.shortlist,
        "dflash2": opt.dflash2.as_ref().map(|p| p.display().to_string()),
        "dflash2_min_conf": std::env::var("AMD_ENGINE_DFLASH2_MIN_CONF")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.0),
        "draft_vocab": opt.draft_vocab.as_ref().map(|v| v.label()).unwrap_or("stock"),
        "prefix_cache_mb": opt.prefix_cache_mb,
        "prefill_chunk_tokens": engine::decode::pf_max(),
        "prefill_format": engine::decode::prefill_format().name(),
        "prefill_scratch_bytes": engine::decode::Decoder::prefill_plan_bytes(opt.ctx),
        "prefill_dense_correction": std::env::var("PF_DENSE_CORRECTION").as_deref().unwrap_or("both"),
        "prefill_expert_correction": std::env::var("PF_EXPERT_CORRECTION").as_deref().unwrap_or("both"),
        "idle_unload_s": opt.idle.map(|d| d.as_secs()),
        "round_log": opt.round_log.as_ref().map(|p| p.display().to_string()),
        "binary": exe.as_ref().map(|p| p.to_string_lossy().into_owned()),
        "binary_mtime": exe
            .and_then(|p| std::fs::metadata(p).ok()?.modified().ok())
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs()),
    });
    let (eog, special) = (app.eog.clone(), app.tok.special_ids());
    let worker = std::thread::Builder::new()
        .name("engine".into())
        .spawn(move || {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                engine_worker::run(rx, w, eog, special, opt, loaded)
            }));
            if r.is_err() {
                eprintln!("amd-engine-server: engine thread panicked; exiting so supervisor can respawn");
                std::process::exit(1);
            }
        })
        .unwrap();

    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async {
        let listener = tokio::net::TcpListener::bind(&addr)
            .await
            .unwrap_or_else(|e| die(format!("cannot listen on {addr}: {e}")));
        eprintln!("amd-engine-server: listening on http://{addr}");
        let serve = axum::serve(listener, router(Arc::new(app)));
        let mut term =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).unwrap();
        tokio::select! {
            r = serve => r.unwrap(),
            _ = tokio::signal::ctrl_c() => {}
            _ = term.recv() => {}
        }
    });
    // Dropping the runtime drops every connection: running requests are cancelled, the job channel
    // closes, and the engine thread frees the card before the process ends.
    drop(rt);
    worker.join().unwrap();
}
