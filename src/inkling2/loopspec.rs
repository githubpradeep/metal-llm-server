//! Experimental greedy decoding benchmark. Only the full model commits state.
use super::{
    encode_chat, forward, is_stop_token, serve::Prefix, ChatMessage, Inkling2GpuModel,
    ThinkingEffort,
};
use std::time::{Duration, Instant};

// Longest suffix first, most recent occurrence on ties. Never look past the
// current prefix, even when replaying a benchmark with a known continuation.
fn lookup(history: &[u32], limit: usize, min_match: usize) -> Vec<u32> {
    for n in (min_match..=history.len().saturating_sub(1).min(32)).rev() {
        let suffix = &history[history.len() - n..];
        if let Some(i) = history[..history.len() - 1]
            .windows(n)
            .rposition(|w| w == suffix)
        {
            return history[i + n..]
                .iter()
                .copied()
                .take(limit)
                .take_while(|&id| !is_stop_token(id))
                .collect();
        }
    }
    Vec::new()
}

// The input is the pending greedy token followed by proposals. Row i predicts
// input[i+1]. Even on first rejection the pending token must be committed.
fn committed(input: &[u32], predictions: &[u32]) -> usize {
    assert_eq!(input.len(), predictions.len());
    1 + input[1..]
        .iter()
        .zip(predictions)
        .take_while(|(a, b)| a == b)
        .count()
}

#[derive(Default)]
struct Stats {
    prefill: Duration,
    proposed: [usize; 2],
    accepted: [usize; 2],
    draft: Duration,
    verify: Duration,
    commit: Duration,
    rejects: usize,
    vetoes: usize,
    steps: usize,
    self_time: Duration,
    self_rows: usize,
}

struct Policy {
    passes: usize,
    experts: u32,
    width: usize,
    short_drafts: bool,
    self_only: bool,
    draft_len: usize,
}

fn generate(
    m: &mut Inkling2GpuModel,
    prompt: &[u32],
    count: usize,
    policy: Option<(&Policy, &super::prefill::Journal)>,
) -> (Vec<u32>, Duration, Stats) {
    m.reset_state();
    let start = Instant::now();
    let mut pending = forward::prefill_prompt(m, prompt);
    let prefill = start.elapsed();
    let mut history = prompt.to_vec();
    let mut stats = Stats {
        prefill,
        ..Stats::default()
    };
    let started = Instant::now();
    let mut misses = 0;
    while history.len() < prompt.len() + count && !is_stop_token(pending) {
        let remaining = prompt.len() + count - history.len();
        if remaining == 1 {
            history.push(pending);
            break;
        }
        let mut candidates = Vec::new();
        let mut source = 0;
        let cycle = Instant::now();
        if let Some((p, _)) = policy {
            let limit = (remaining - 2).min(p.width);
            if let Some(df) = &m.dflash2 {
                // The anchor token sits at the next uncontested position; the
                // features it is conditioned on are the last committed row.
                if !p.self_only && limit >= 32 {
                    history.push(pending);
                    candidates = lookup(&history, limit, 6);
                    history.pop();
                    if candidates.len() < 32 {
                        candidates.clear();
                    }
                }
                if candidates.is_empty() && limit > 0 {
                    source = 1;
                    let t = Instant::now();
                    candidates = df
                        .propose(m, pending, limit.clamp(1, 7).min(p.draft_len), m.pos)
                        .into_iter()
                        .take_while(|&id| !is_stop_token(id))
                        .collect();
                    stats.draft += t.elapsed();
                }
            } else if let Some(ds) = &m.dspark {
                if !p.self_only && limit >= 32 {
                    history.push(pending);
                    candidates = lookup(&history, limit, 6);
                    history.pop();
                    if candidates.len() < 32 {
                        candidates.clear();
                    }
                }
                if candidates.is_empty() && limit > 0 {
                    source = 1;
                    let t = Instant::now();
                    candidates = ds
                        .propose(m, pending, limit.min(p.draft_len))
                        .into_iter()
                        .take_while(|&id| !is_stop_token(id))
                        .collect();
                    stats.draft += t.elapsed();
                }
            } else if !p.self_only {
                history.push(pending);
                candidates = lookup(&history, limit, if p.short_drafts { 3 } else { 6 });
                history.pop();
            }
            if m.dspark.is_none() && m.dflash2.is_none() && !p.short_drafts {
                // Require long copy spans in the default experiment: partial
                // acceptance leaves little margin for a separate sparse probe.
                if candidates.len() < 32 {
                    candidates.clear();
                } else if p.passes > 0 {
                    let t = Instant::now();
                    let saved = Prefix::capture(m, history.clone(), pending, 1);
                    let probe = forward::draft(m, pending, p.passes, p.experts);
                    saved.restore(m);
                    stats.draft += t.elapsed();
                    if candidates[0] != probe {
                        candidates.clear();
                        stats.vetoes += 1;
                    }
                }
            }
            // Avoid paying for an unproductive self-draft throughout a job.
            if m.dspark.is_none()
                && m.dflash2.is_none()
                && p.short_drafts
                && candidates.is_empty()
                && limit > 0
                && p.passes > 0
                && (p.self_only || misses < 2)
            {
                source = 1;
                let t = Instant::now();
                let draft_len = limit.min(p.draft_len);
                let saved = Prefix::capture(m, history.clone(), pending, draft_len);
                let mut id = pending;
                for _ in 0..draft_len {
                    id = forward::draft(m, id, p.passes, p.experts);
                    if is_stop_token(id) {
                        break;
                    }
                    candidates.push(id);
                }
                saved.restore(m);
                stats.draft += t.elapsed();
                misses += 1;
            }
        }
        if candidates.is_empty() {
            history.push(pending);
            pending = forward::forward_token(m, pending, true);
            continue;
        }
        let mut input = vec![pending];
        input.extend_from_slice(&candidates);
        let t = Instant::now();
        let journal = policy.unwrap().1;
        let predictions = forward::verify(m, &input, journal);
        stats.verify += t.elapsed();
        let keep = committed(&input, &predictions);
        let t = Instant::now();
        journal.commit(m, keep);
        stats.commit += t.elapsed();
        stats.rejects += usize::from(keep < input.len());
        stats.proposed[source] += candidates.len();
        stats.accepted[source] += keep - 1;
        if source == 1 {
            stats.self_rows += input.len();
            stats.self_time += cycle.elapsed();
            if keep > 1 {
                misses = 0;
            }
        }
        history.extend_from_slice(&input[..keep]);
        pending = predictions[keep - 1];
        debug_assert_eq!(m.pos as usize, history.len());
    }
    stats.steps = m.pos as usize - prompt.len();
    (history.split_off(prompt.len()), started.elapsed(), stats)
}

pub fn run(model: &str, args: &[String]) {
    let arg = |key: &str| args.windows(2).find(|a| a[0] == key).map(|a| a[1].as_str());
    let number = |key, default| {
        arg(key).map_or(default, |s| {
            s.parse::<usize>().expect("expected unsigned integer")
        })
    };
    let ctx = number("--ctx", 2048);
    let count = number("-n", 96);
    let passes = number("--passes", 1);
    let experts = number("--experts", 4);
    let sidecar = arg("--dspark");
    let dflash2 = arg("--dflash2");
    if args
        .iter()
        .any(|s| s == "--check-dspark" || s == "--with-lookup" || s == "--dspark")
    {
        assert!(
            sidecar.is_some_and(|path| std::path::Path::new(path).is_file()),
            "expected --dspark PATH to the Q8_0 DSpark GGUF"
        );
    }
    let self_only = args.iter().any(|s| s == "--self-only")
        || ((sidecar.is_some() || dflash2.is_some()) && !args.iter().any(|s| s == "--with-lookup"));
    let short_drafts = self_only || args.iter().any(|s| s == "--short-drafts");
    let width = number("--width", if short_drafts { 8 } else { 64 });
    let draft_len = number("--draft-len", 2);
    let sweep = args.iter().any(|s| s == "--dspark-sweep");
    assert!(
        !sweep || (sidecar.is_some() && width >= 7),
        "--dspark-sweep requires --dspark PATH and width >= 7"
    );
    assert!(
        sidecar.is_none() || (draft_len <= 7 && draft_len <= width),
        "DSpark supports 1–7 proposals plus the anchor"
    );
    assert!((1..=15).contains(&draft_len) && (!self_only || passes > 0 || sidecar.is_some()));
    let min_width = if short_drafts { 1 } else { 32 };
    assert!(
        (1..=8).contains(&experts)
            && (min_width..=128).contains(&width)
            && count >= 2
            && count < ctx
    );
    let text = match arg("--prompt-file") {
        Some(path) => std::fs::read_to_string(path).expect("read prompt"),
        None => "Return only the complete Python code below, changing the final addition to subtraction. Keep all other lines unchanged.\n```python\ndef calculate_total(items, tax_rate, discount):\n    subtotal = sum(item.price * item.quantity for item in items)\n    taxable_amount = max(0, subtotal - discount)\n    tax_amount = taxable_amount * tax_rate\n    return taxable_amount + tax_amount\n```".into(),
    };
    let mut m = Inkling2GpuModel::load(model, ctx).expect("load Inkling");
    assert!(passes <= m.cfg.loop_count && m.prefill.is_some());
    let mut ids = encode_chat(
        &m.tok,
        &[ChatMessage {
            role: "user".into(),
            content: text,
        }],
        ThinkingEffort::None,
    );
    if !args.iter().any(|s| s == "--free-response") {
        ids.extend([super::special::MESSAGE_MODEL, super::special::CONTENT_TEXT]);
    }
    assert!(
        ids.len() <= ctx - count,
        "increase --ctx for prompt + generation"
    );
    let (reference, elapsed, baseline) = generate(&mut m, &ids, count, None);
    assert!(reference.len() > 1, "insufficient greedy tokens");
    let steps = baseline.steps;
    println!(
        "prompt={} generated={} greedy={:.2} steps/s prefill_ms={}",
        ids.len(),
        reference.len(),
        steps as f64 / elapsed.as_secs_f64(),
        baseline.prefill.as_millis()
    );
    println!("{}", m.tok.decode(&reference, false).unwrap());

    // Teacher-forced cost floor, independent of the proposal source.
    let mut journal = super::prefill::Journal::new(&m, (width + 1).max(32));
    m.reset_state();
    forward::prefill_prompt(&mut m, &ids);
    if args.iter().any(|s| s == "--profile-verify") {
        assert!(journal.fast && reference.len() >= 9);
        profile_verify(&mut m, &reference, &mut journal);
        return;
    }
    for n in [2, 3, 4, 8, 9, 16, 32]
        .into_iter()
        .filter(|&n| n < reference.len())
    {
        let t = Instant::now();
        let got = forward::verify(&mut m, &reference[..n], &journal);
        let ms = t.elapsed().as_secs_f64() * 1000.;
        assert_eq!(got, reference[1..=n], "verification mismatch at width {n}");
        println!(
            "verify rows={n} ms={ms:.2} ideal_steps/s={:.2} max_draft_ms/token={:.2}",
            n as f64 * 1000. / ms,
            (n as f64 * elapsed.as_secs_f64() * 1000. / steps as f64 - ms) / (n - 1) as f64
        );
    }
    if let Some(path) = dflash2 {
        let g = crate::gguf::Gguf::open(path);
        m.dflash2 = Some(super::dflash2::Draft2::load(&m, &g, ctx));
    }
    if let Some(path) = sidecar {
        m.dspark = Some(super::dspark::DSpark::load(&m, path, ctx));
        if args.iter().any(|s| s == "--check-dspark") {
            assert!(
                reference.len() >= 10,
                "--check-dspark requires at least 10 generated tokens"
            );
            super::dspark::check_handoff(&mut m, &ids, &reference, &journal);
        }
    }
    let cases = if sweep {
        vec![(0, 2), (0, 3), (0, 4), (0, 7)]
    } else if sidecar.is_none() && passes > 0 {
        vec![(0, draft_len), (passes, draft_len)]
    } else {
        vec![(0, draft_len)]
    };
    for (loops, draft_len) in cases {
        if self_only && loops == 0 && sidecar.is_none() {
            continue;
        }
        let policy = Policy {
            passes: loops,
            experts: experts as u32,
            width,
            short_drafts,
            self_only,
            draft_len,
        };
        let (got, time, s) = generate(&mut m, &ids, count, Some((&policy, &journal)));
        assert_eq!(got, reference, "LoopSpec diverged from greedy");
        assert_eq!(s.steps, steps);
        let label = if dflash2.is_some() {
            format!("dflash2 len={draft_len}")
        } else if sidecar.is_some() {
            format!("dspark len={draft_len}")
        } else {
            format!("passes={loops} experts={experts}")
        };
        println!("{label} width={width} steps/s={:.2} speedup={:.3}x copy={}/{} draft={}/{} rejects={} vetoes={} draft_ms={} verify_ms={} commit_ms={} prefill_ms={} greedy_match=true",
            steps as f64/time.as_secs_f64(), elapsed.as_secs_f64()/time.as_secs_f64(),
            s.accepted[0],s.proposed[0],s.accepted[1],s.proposed[1],s.rejects,s.vetoes,
            s.draft.as_millis(),s.verify.as_millis(),s.commit.as_millis(),s.prefill.as_millis());
        if s.self_rows > 0 {
            // Each cycle always advances the pending row. Only the additional
            // candidate rows need acceptance to pay for draft + verify + commit.
            let cycles = s.self_rows - s.proposed[1];
            let equivalent = s.self_time.as_secs_f64() * steps as f64 / elapsed.as_secs_f64();
            println!("draft cycles={cycles} actual_accept={:.1}% break_even_accept={:.1}% perfect_steps/s={:.2}",
                100. * s.accepted[1] as f64 / s.proposed[1] as f64,
                100. * (equivalent - cycles as f64) / s.proposed[1] as f64,
                s.self_rows as f64 / s.self_time.as_secs_f64());
        }
    }
}

fn profile_verify(
    m: &mut Inkling2GpuModel,
    reference: &[u32],
    journal: &mut super::prefill::Journal,
) {
    let rows: usize = std::env::var("INK2_PROFILE_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    assert!((2..=8).contains(&rows) && reference.len() > rows);
    let phases = ["dense", "attention", "gate_up", "down", "head"];
    let mut deltas = [0.; 5];
    let mut base = 0.;
    let samples = ((reference.len() - 1) / 8).min(8);
    let stride = m.pos as usize + samples * 8;
    let trace = m.metal.new_buffer_f32(m.cfg.n_slots * stride * 8);
    let widths = [2, 3, 4, 8];
    let mut distinct = [0usize; 4];
    let mut shared = [0usize; 4];
    for sample in 0..samples {
        let seq = &reference[sample * 8..];
        let mut measure = |replay| {
            journal.replay = replay;
            let start = Instant::now();
            let got = forward::verify(m, &seq[..rows], journal);
            let ms = start.elapsed().as_secs_f64() * 1000.;
            assert_eq!(got, seq[1..=rows]);
            ms
        };
        let before = measure(None);
        let mut times = [0.; 5];
        for i in 0..5 {
            let j = (i + sample) % phases.len();
            times[j] = measure(Some(phases[j]));
        }
        let baseline = (before + measure(None)) / 2.;
        base += baseline;
        for i in 0..5 {
            deltas[i] += (times[i] - baseline) / 2.;
        }
        m.route_trace = Some((trace.clone(), stride));
        for (i, n) in widths.into_iter().enumerate() {
            assert_eq!(forward::verify(m, &seq[..n], journal), seq[1..=n]);
            // Verification has synchronized the shared buffer; slots are indexed
            // by absolute position, including the extra visits to loop layers.
            let routes = |slot: usize| unsafe {
                let start = (slot * stride + m.pos as usize) * 8;
                std::slice::from_raw_parts(trace.contents().cast::<u32>().add(start), n * 8)
            };
            for slot in 0..m.cfg.n_slots {
                let ids = routes(slot);
                distinct[i] += ids
                    .iter()
                    .fold(0u128, |mask, &id| mask | (1u128 << id))
                    .count_ones() as usize;
                if m.cfg.slot_pass[slot] > 0 {
                    let prev = if m.cfg.slot_pass[slot] == 1 {
                        m.cfg.slot_phys[slot]
                    } else {
                        slot - (m.cfg.loop_end - m.cfg.loop_start)
                    };
                    for (a, b) in ids.chunks_exact(8).zip(routes(prev).chunks_exact(8)) {
                        shared[i] += a.iter().filter(|id| b.contains(id)).count();
                    }
                }
            }
        }
        m.route_trace = None;
        journal.commit(m, 8);
    }
    println!(
        "verify profile samples={samples} rows={rows} baseline_ms={:.2}",
        base / samples as f64
    );
    for (phase, ms) in phases.into_iter().zip(deltas) {
        println!("{phase} marginal_ms={:.2}", ms / samples as f64);
    }
    for (i, n) in widths.into_iter().enumerate() {
        let unique = distinct[i] as f64 / (samples * m.cfg.n_slots) as f64;
        let same = shared[i] as f64 / (samples * (m.cfg.n_slots - m.cfg.n_layer) * n * 8) as f64;
        println!(
            "rows={n} distinct={unique:.2}/{} redundant={:.1}% previous_visit={:.1}%",
            n * 8,
            100. * (1. - unique / (n * 8) as f64),
            100. * same
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn longest_match_and_no_future_tokens() {
        let h = [1, 2, 3, 4, 5, 6, 2, 3, 4, 9, 1, 2, 3, 4];
        assert_eq!(lookup(&h, 2, 3), [5, 6]);
        assert_eq!(lookup(&[7, 7, 7, 7], 8, 3), [7]);
        assert!(lookup(&[1, 2, 3], 4, 3).is_empty());
    }
    #[test]
    fn rejection_never_commits_the_wrong_token() {
        let input = [1, 2, 3, 4];
        for i in 0..4 {
            let mut predictions = [2, 3, 4, 5];
            predictions[i] = 99;
            assert_eq!(committed(&input, &predictions), i + 1);
        }
    }
}
