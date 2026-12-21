//! Measure incremental parsing independently of tokenization and HTTP delivery.
use keel_models::deepseek_v41::{output_parser, tokens::Controls};
use keel_render::{FinishReason, OutputSpec};
use std::{hint::black_box, time::Instant};

#[derive(clap::Parser)]
struct Args {
    #[arg(long, default_value_t = 4096)]
    tokens: usize,
}

fn main() {
    let args: Args = keel_bench::parse(env!("CARGO_CRATE_NAME"));
    assert!(args.tokens > 0);
    let controls = Controls {
        bos: 1,
        eos: 2,
        thinking_start: 3,
        thinking_end: 4,
        dsml: 5,
        image: 6,
    };
    for (case, pieces) in [
        ("plain", [" language", " model", " text", "."]),
        ("mixed", [" a", "\n", "<th", "is>"]),
        ("escaped", ["<th", "ink>", "｜", "\0"]),
    ] {
        let mut samples = Vec::new();
        for round in 0..35 {
            let mut parser = output_parser(controls, &OutputSpec::default());
            let mut events = Vec::with_capacity(4);
            let start = Instant::now();
            for i in 0..args.tokens {
                parser
                    .push(black_box(7), black_box(pieces[i % 4]), &mut events)
                    .unwrap();
                black_box(&events);
                events.clear();
            }
            parser.finish(FinishReason::Length, &mut events).unwrap();
            let elapsed = start.elapsed().as_nanos();
            assert_eq!(parser.usage().completion_tokens, args.tokens);
            if round >= 4 {
                samples.push(elapsed);
            }
        }
        samples.sort_unstable();
        println!(
            "case={case} tokens={} median_ns_per_token={:.2}",
            args.tokens,
            samples[15] as f64 / args.tokens as f64
        );
    }
}
