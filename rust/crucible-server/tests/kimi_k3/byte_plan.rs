//! Exact payloads, paged pools, the smallest slot, peaks and admission.
use crate::fixture::*;
use crucible_server::kimi_k3::byte_plan::*;
use crucible_server::kimi_k3::checked_bytes::{align_up, ceil_divide, product, sum};
use crucible_server::kimi_k3::geometry::Geometry;
use crucible_server::kimi_k3::Error;

const GIB: u64 = 1 << 30;
/// 69 layers x 96 heads x (a 128 x 128 matrix + 3 streams x 3 taps x 128 channels) x 4 bytes.
const RECURRENT: u64 = 464_633_856;
/// The BF16 embedding.
const EMBEDDING: u64 = 163_840 * 7168 * 2;
/// Nine rows of 7168 FP32 values.
const ATTN_RES_ROW: u64 = 258_048;

fn published(pages: PageLayout) -> Result<Planner, Error> {
    let g = published_geometry(true);
    Planner::new(&g, &published_schedule(&g), &StorageFormats::default(), pages)
}

fn planner() -> Planner {
    published(PageLayout::default()).unwrap()
}

fn tiny(pages: PageLayout) -> Planner {
    let g = tiny_geometry(true);
    Planner::new(&g, &tiny_schedule(&g), &StorageFormats::default(), pages).unwrap()
}

#[test]
fn checked_arithmetic_refuses_a_wrap() {
    assert_eq!(sum(&[u64::MAX - 1, 1]), Ok(u64::MAX));
    assert_eq!(sum(&[u64::MAX, 1]), Err(Error::Overflow));
    assert_eq!(product(&[1 << 32, 1 << 31]), Ok(1 << 63));
    assert_eq!(product(&[1 << 32, 1 << 32]), Err(Error::Overflow));
    assert_eq!((ceil_divide(u64::MAX, 2), ceil_divide(6, 3), ceil_divide(7, 3)), (Ok(1 << 63), Ok(2), Ok(3)));
    assert_eq!((align_up(0, 256), align_up(1, 256), align_up(256, 256)), (Ok(0), Ok(256), Ok(256)));
    assert_eq!(align_up(u64::MAX, 256), Err(Error::Overflow));
    assert_refuses!(ceil_divide(1, 0), "divide");
    assert_refuses!(align_up(1, 0), "divide");
}

#[test]
fn the_exact_payload_matches_the_published_dimensions() {
    let payload = |dsa: bool, formats: StorageFormats| {
        let g = published_geometry(dsa);
        StatePayload::new(&g, &published_schedule(&g), &formats)
    };
    let (k31, k3) =
        (payload(true, StorageFormats::default()).unwrap(), payload(false, StorageFormats::default()).unwrap());
    assert_eq!(k31.recurrent_bytes, 69 * 96 * (128 * 128 + 3 * 3 * 128) * 4);
    assert_eq!((k31.recurrent_bytes, k3.recurrent_bytes), (RECURRENT, RECURRENT));
    // 24 layers x (512 latent + 64 extra key + 128 index key) x 2 bytes. Dense MLA has no index row.
    assert_eq!((k31.global_bytes_per_token, k3.global_bytes_per_token), (33_792, 27_648));
    // Seven complete blocks, one partial block and the embedding.
    assert_eq!(k31.attn_res_bytes_per_row, ATTN_RES_ROW);
    assert_eq!(k31.sequence_bytes(1 << 17), Ok(RECURRENT + 33 * GIB / 8));
    assert_eq!(k31.sequence_bytes(1 << 20), Ok(RECURRENT + 33 * GIB));
    assert_eq!(k31.sequence_bytes(u64::MAX), Err(Error::Overflow));

    let scaled = ElementFormat::Fp8Scaled; // each row adds one FP32 scale
    let fp8 = StorageFormats { latent: scaled, extra_key: scaled, index_key: scaled, ..Default::default() };
    assert_eq!(payload(true, fp8).unwrap().global_bytes_per_token, 24 * (516 + 68 + 132));
    assert_refuses!(
        payload(true, StorageFormats { kda_state: scaled, ..Default::default() }),
        "kda_state cannot be FP8"
    );
    assert_refuses!(
        payload(true, StorageFormats { conv_history: scaled, ..Default::default() }),
        "conv_history cannot be"
    );
    let g = published_geometry(true);
    let other = StatePayload::new(&g, &tiny_schedule(&tiny_geometry(true)), &StorageFormats::default());
    assert_refuses!(other, "the schedule does not match the geometry");
}

/// The published scenario: 335e9 weights on 128 GiB, a 16 GiB reserve, and one sequence of 128 Ki or 1 Mi tokens. Each
/// line has the rate in thousandths of a bit, then GiB: weights, free before and after the reserve, and free with the
/// state of each context.
#[test]
fn the_planner_gives_the_18_rows_of_the_scenario() {
    const TABLE: [(u64, [&str; 5]); 18] = [
        (2400, ["93.598", "34.402", "18.402", "13.844", "-15.031"]),
        (2500, ["97.498", "30.502", "14.502", "9.944", "-18.931"]),
        (2600, ["101.398", "26.602", "10.602", "6.045", "-22.830"]),
        (2700, ["105.298", "22.702", "6.702", "2.145", "-26.730"]),
        (2800, ["109.198", "18.802", "2.802", "-1.755", "-30.630"]),
        (2900, ["113.097", "14.903", "-1.097", "-5.655", "-34.530"]),
        (3000, ["116.997", "11.003", "-4.997", "-9.555", "-38.430"]),
        (3100, ["120.897", "7.103", "-8.897", "-13.455", "-42.330"]),
        (3200, ["124.797", "3.203", "-12.797", "-17.355", "-46.230"]),
        (3300, ["128.697", "-0.697", "-16.697", "-21.255", "-50.130"]),
        (3400, ["132.597", "-4.597", "-20.597", "-25.155", "-54.030"]),
        (3500, ["136.497", "-8.497", "-24.497", "-29.055", "-57.930"]),
        (3600, ["140.397", "-12.397", "-28.397", "-32.955", "-61.830"]),
        (3700, ["144.297", "-16.297", "-32.297", "-36.855", "-65.730"]),
        (3800, ["148.197", "-20.197", "-36.197", "-40.754", "-69.629"]),
        (3900, ["152.097", "-24.097", "-40.097", "-44.654", "-73.529"]),
        (4000, ["155.997", "-27.997", "-43.997", "-48.554", "-77.429"]),
        (4250, ["165.746", "-37.746", "-53.746", "-58.304", "-87.179"]),
    ];
    let payload = planner().payload();
    let state = |tokens: u64| payload.sequence_bytes(tokens).unwrap() as i64;
    let gib = |bytes: i64| format!("{:.3}", bytes as f64 / GIB as f64);
    for (milli_bpw, want) in TABLE {
        let weights = weight_bytes_at_rate(335_000_000_000, milli_bpw).unwrap() as i64;
        assert_eq!(weights, 41_875_000 * milli_bpw as i64);
        let free = (128 * GIB) as i64 - weights;
        let reserved = free - (16 * GIB) as i64;
        let row = [weights, free, reserved, reserved - state(1 << 17), reserved - state(1 << 20)];
        assert_eq!(row.map(gib), want, "{milli_bpw}");
    }
}

#[test]
fn a_weight_rate_rounds_up_to_a_whole_byte() {
    assert_eq!((weight_bytes_at_rate(1, 2500), weight_bytes_at_rate(3, 4250)), (Ok(1), Ok(2)));
    assert_eq!(weight_bytes_at_rate(0, 2500), Ok(0));
    assert_eq!(weight_bytes_at_rate(u64::MAX / 2, 2600), Err(Error::Overflow));
    assert_refuses!(weight_bytes_at_rate(1, 0), "milli_bpw");
}

#[test]
fn slots_share_a_pool_of_whole_segments() {
    let plan = |slots: u64, context: u64| planner().paged_state(slots, context);
    let a = plan(1, 131_072).unwrap();
    assert_eq!((a.page_bytes, a.segment_bytes), (64 * 33_792, 512 * 64 * 33_792));
    assert_eq!((a.pages_per_slot, a.segments, a.pool_bytes), (2048, 4, 33 * GIB / 8));
    // One more token takes one more page, and that page takes one more segment.
    let b = plan(1, 131_073).unwrap();
    assert_eq!((b.pages_per_slot, b.segments, b.pool_bytes), (2049, 5, 5 * a.segment_bytes));
    assert_eq!([1, 65_536, 65_537].map(|context| plan(1, context).unwrap().segments), [2, 2, 3]);
    assert_eq!(plan(2, 49_152).unwrap().segments, 3); // two slots of 1.5 segments
    assert_eq!(a.recurrent_slot_bytes, RECURRENT); // each array is already a multiple of 256 bytes
    assert_eq!(plan(3, 64).unwrap().recurrent_bytes, 3 * RECURRENT);

    assert_refuses!(plan(0, 64), "slots must be positive");
    assert_refuses!(plan(1, 0), "the context must be in 1..1048576");
    assert_refuses!(plan(1, (1 << 20) + 1), "the context must be in 1..1048576");
    assert_eq!(plan(u64::from(u32::MAX), 1 << 20), Err(Error::Overflow));
    for pages in [
        PageLayout { page_tokens: 0, ..Default::default() },
        PageLayout { pages_per_segment: 0, ..Default::default() },
        PageLayout { min_segments: 0, ..Default::default() },
    ] {
        assert_refuses!(published(pages).map(|_| ()), "each page layout value must be positive");
    }
}

/// Small arrays round up one by one: two planes of one layer never share an aligned block.
#[test]
fn each_array_has_its_own_aligned_block() {
    let pages = PageLayout { page_tokens: 4, pages_per_segment: 2, min_segments: 1 };
    let t = tiny(pages).paged_state(1, 9).unwrap();
    assert_eq!(t.page_bytes, 4 * 3 * (5 + 3 + 4) * 2);
    assert_eq!((t.pages_per_slot, t.segments, t.segment_bytes), (3, 2, 3 * 3 * 256));
    assert_eq!(t.recurrent_slot_bytes, 6 * (256 + 512)); // 3 x 4 x 4 x 4 = 192 and 3 x 12 x 3 x 4 = 432
    let g = tiny_geometry(false); // no index plane without an index
    let dense = Planner::new(&g, &tiny_schedule(&g), &StorageFormats::default(), pages).unwrap();
    assert_eq!(dense.paged_state(1, 9).unwrap().segment_bytes, 3 * 2 * 256);
}

fn whole(bytes: u64) -> Resident {
    Resident { total: bytes, largest_allocation: bytes }
}

fn scenario(milli_bpw: u64) -> FixedBytes {
    let total = weight_bytes_at_rate(335_000_000_000, milli_bpw).unwrap();
    FixedBytes {
        weights: Resident { total, largest_allocation: EMBEDDING },
        host_reserve: 11 * GIB,
        conversation_cache: 2 * GIB,
        other_reserve: 3 * GIB,
        ..Default::default()
    }
}

#[test]
fn the_load_peak_and_the_serve_peak_do_not_add() {
    let one = SlotRequest { context: 131_072, ..Default::default() };
    let plan = |fixed: FixedBytes, request: SlotRequest| planner().memory(&fixed, &request);
    let fixed = scenario(2600);
    let base = plan(fixed, one).unwrap();
    assert_eq!(base.load_peak_bytes, 108_875_000_000 + 16 * GIB);
    assert_eq!(base.serve_peak_bytes, base.load_peak_bytes + 33 * GIB / 8 + RECURRENT + ATTN_RES_ROW);
    assert_eq!((base.peak_bytes, base.largest_allocation_bytes), (base.serve_peak_bytes, EMBEDDING));
    assert_eq!((base.attn_res_bytes, base.snapshot_bytes), (ATTN_RES_ROW, 0));

    // The residual rows grow with the live rows and not with the context.
    let wide = plan(fixed, SlotRequest { snapshots: 3, live_rows: 512, ..one }).unwrap();
    assert_eq!(wide.serve_peak_bytes - base.serve_peak_bytes, 3 * RECURRENT + 511 * ATTN_RES_ROW);

    let staged = FixedBytes { load_staging: 20 * GIB, prefill_scratch: GIB, ..fixed };
    let plan_staged = plan(staged, one).unwrap();
    assert_eq!(plan_staged.load_peak_bytes, base.load_peak_bytes + 20 * GIB);
    assert_eq!(plan_staged.serve_peak_bytes, base.serve_peak_bytes + GIB);
    assert_eq!(plan_staged.peak_bytes, plan_staged.load_peak_bytes);
    assert_eq!(plan_staged.largest_allocation_bytes, 20 * GIB);
    let sides = FixedBytes { media: whole(5 * GIB), draft: whole(7 * GIB), ..staged };
    assert_eq!(plan(sides, one).unwrap().peak_bytes, plan_staged.peak_bytes + 12 * GIB);

    let huge = Resident { total: u64::MAX - GIB, largest_allocation: 1 };
    assert_eq!(plan(FixedBytes { weights: huge, ..fixed }, one), Err(Error::Overflow));
    assert_refuses!(plan(fixed, SlotRequest { live_rows: 0, ..one }), "live_rows must be positive");
}

/// Each part of a plan can be the largest allocation.
#[test]
fn the_largest_allocation_covers_every_part() {
    let planner = tiny(PageLayout { page_tokens: 1, pages_per_segment: 1, min_segments: 1 });
    let one = SlotRequest { context: 1, ..Default::default() };
    let largest =
        |fixed: FixedBytes, request: SlotRequest| planner.memory(&fixed, &request).unwrap().largest_allocation_bytes;
    let none = FixedBytes::default();
    let slot = 6 * (256 + 512);
    assert_eq!(largest(none, one), slot);
    assert_eq!(largest(FixedBytes { weights: whole(9000), ..none }, one), 9000);
    assert_eq!(largest(FixedBytes { media: whole(9000), ..none }, one), 9000);
    assert_eq!(largest(FixedBytes { draft: whole(9000), ..none }, one), 9000);
    assert_eq!(largest(FixedBytes { load_staging: 9000, ..none }, one), 9000);
    assert_eq!(largest(FixedBytes { prefill_scratch: 9000, ..none }, one), 9000);
    assert_eq!(
        largest(FixedBytes { host_reserve: 9000, conversation_cache: 9000, other_reserve: 9000, ..none }, one),
        slot
    );
    // Two complete blocks, the open block and the embedding: four rows of 16 FP32 values.
    assert_eq!(largest(none, SlotRequest { live_rows: 100, ..one }), 100 * 4 * 16 * 4);
    assert_eq!(planner.paged_state(1, 1).unwrap().segment_bytes, 3 * 3 * 256);
    let coarse = tiny(PageLayout { page_tokens: 64, pages_per_segment: 8, min_segments: 1 });
    assert_eq!(coarse.memory(&none, &one).unwrap().largest_allocation_bytes, 3 * (10 + 6 + 8) * 512);
}

/// Media and draft weights are resident like the text weights, so their largest allocations count too.
#[test]
fn each_weight_total_has_its_own_allocation_limit() {
    let planner = tiny(PageLayout { page_tokens: 1, pages_per_segment: 1, min_segments: 1 });
    let one = SlotRequest { context: 1, ..Default::default() };
    let limits = MemoryLimits { device_bytes: 65_536, host_available_bytes: 65_536, largest_allocation_bytes: 8192 };
    let text = FixedBytes { weights: whole(1024), ..Default::default() };
    type With = fn(FixedBytes, Resident) -> FixedBytes;
    let sides: [(&str, With); 3] = [
        ("weights", |fixed, weights| FixedBytes { weights, ..fixed }),
        ("media", |fixed, media| FixedBytes { media, ..fixed }),
        ("draft", |fixed, draft| FixedBytes { draft, ..fixed }),
    ];
    for (name, with) in sides {
        let part = |total: u64, largest_allocation: u64| with(text, Resident { total, largest_allocation });
        for (total, largest) in [(16_384, 0), (16_384, 16_385), (0, 1)] {
            let refused = planner.memory(&part(total, largest), &one);
            assert_refuses!(refused, &format!("the largest allocation of {name} must be in 1..total"));
        }
        let Admission::Refused { plan, reason } = planner.admit(&part(16_384, 16_384), &one, &limits).unwrap() else {
            panic!("{name}: one allocation of 16384 bytes passed a limit of 8192 bytes");
        };
        assert_eq!(plan.largest_allocation_bytes, 16_384);
        assert_eq!(reason, "one allocation of 16384 bytes is larger than the limit of 8192");
        let halves = planner.admit(&part(16_384, 8192), &one, &limits).unwrap();
        assert!(matches!(halves, Admission::Granted { .. }), "{name}: two parts of 8192 bytes");
    }
}

fn uma(gib: u64) -> MemoryLimits {
    MemoryLimits { device_bytes: gib * GIB, host_available_bytes: gib * GIB, largest_allocation_bytes: gib * GIB }
}

fn granted(admission: Result<Admission, Error>) -> (u64, u64, bool, MemoryPlan) {
    match admission.unwrap() {
        Admission::Granted { slots, context, reduced, plan } => (slots, context, reduced, plan),
        Admission::Refused { reason, .. } => panic!("refused: {reason}"),
    }
}

fn refused(admission: Result<Admission, Error>) -> String {
    match admission.unwrap() {
        Admission::Refused { reason, .. } => reason,
        granted => panic!("granted: {granted:?}"),
    }
}

#[test]
fn admission_cuts_the_context_before_the_slots() {
    let admit = |milli_bpw: u64, request: SlotRequest| planner().admit(&scenario(milli_bpw), &request, &uma(128));
    let want = SlotRequest { context: 131_072, min_context: 4096, ..Default::default() };
    let (slots, context, reduced, _) = granted(admit(2600, want));
    assert_eq!((slots, context, reduced), (1, 131_072, false));
    // 1 Mi tokens fit at no listed rate: the context goes down to the last whole segment that fits.
    let million = SlotRequest { context: 1 << 20, ..want };
    let (slots, context, reduced, plan) = granted(admit(2600, million));
    assert_eq!((slots, context, reduced), (1, 9 * 32_768, true));
    assert!(plan.peak_bytes <= 128 * GIB && plan.peak_bytes + plan.state.segment_bytes > 128 * GIB);
    let (slots, shared, reduced, _) = granted(admit(2600, SlotRequest { slots: 4, ..million }));
    assert!(slots == 4 && reduced && (4096..context).contains(&shared));
    // The slots go down only when the smallest context of all of them does not fit.
    let (slots, context, reduced, _) = granted(admit(2600, SlotRequest { slots: 4, min_context: 131_072, ..million }));
    assert!(slots == 2 && reduced && context >= 131_072);
}

#[test]
fn a_pack_without_room_for_one_smallest_slot_is_refused() {
    let want = SlotRequest { context: 131_072, min_context: 4096, ..Default::default() };
    // The reserve alone is past the limit at 2.9 bits.
    let peak = planner().memory(&scenario(2900), &SlotRequest { context: 4096, ..want }).unwrap().peak_bytes;
    let text = format!("one slot of 4096 tokens needs {peak} bytes and the limit is {}", 128 * GIB);
    for slots in [1, 4] {
        assert_eq!(refused(planner().admit(&scenario(2900), &SlotRequest { slots, ..want }, &uma(128))), text);
    }
    // The plan of a refusal is the plan of the smallest slot.
    let Ok(Admission::Refused { plan, .. }) =
        planner().admit(&scenario(2900), &SlotRequest { slots: 4, ..want }, &uma(128))
    else {
        panic!("the smallest slot does not fit");
    };
    assert_eq!(plan.peak_bytes, peak);

    // Each limit works alone.
    let admit = |limits: MemoryLimits| planner().admit(&scenario(2600), &want, &limits);
    let full = uma(128);
    assert!(refused(admit(MemoryLimits { host_available_bytes: 110 * GIB, ..full })).contains("one slot of 4096"));
    assert!(refused(admit(MemoryLimits { device_bytes: 110 * GIB, ..full })).contains("one slot of 4096"));
    assert!(refused(admit(MemoryLimits { largest_allocation_bytes: EMBEDDING - 1, ..full })).contains("one allocation"));
    granted(admit(MemoryLimits { largest_allocation_bytes: EMBEDDING, ..full }));
    // A peak equal to the limit fits, so the reason is the allocation.
    let exact = planner().memory(&scenario(2600), &SlotRequest { context: 4096, ..want }).unwrap().peak_bytes;
    let exact = MemoryLimits { device_bytes: exact, ..full };
    assert!(refused(admit(MemoryLimits { largest_allocation_bytes: 1, ..exact })).contains("one allocation"));
    assert!(refused(admit(MemoryLimits { device_bytes: exact.device_bytes - 1, ..full })).contains("one slot of 4096"));
    granted(admit(exact));
}

#[test]
fn a_request_without_an_answer_is_an_error() {
    let admit = |request: SlotRequest, limits: MemoryLimits| planner().admit(&scenario(2600), &request, &limits);
    let want = SlotRequest { context: 64, ..Default::default() };
    assert_refuses!(admit(SlotRequest { min_context: 65, ..want }, uma(128)), "min_context must be in 1..context");
    assert_refuses!(admit(SlotRequest { min_context: 0, ..want }, uma(128)), "min_context must be in 1..context");
    assert_refuses!(admit(SlotRequest { slots: 0, ..want }, uma(128)), "slots must be positive");
    // A context past the model is an error at each memory size. It must not depend on where the search stops.
    for gib in [1, 128, 1 << 20] {
        let long = SlotRequest { context: (1 << 20) + 1, ..want };
        assert_refuses!(admit(long, uma(gib)), "the context must be in 1..1048576");
    }
    assert_eq!(admit(SlotRequest { slots: u64::MAX, ..want }, uma(128)), Err(Error::Overflow));
    // The search over the slots takes few steps, so a large count gives an answer at once. 10.602 GiB are free before the
    // state. Two segments take 2.063 GiB of it, and 19 recurrent states of 0.433 GiB fit in the rest.
    let (slots, ..) = granted(admit(SlotRequest { slots: 4_000_000_000, ..want }, uma(128)));
    assert_eq!(slots, 19);
}

/// Admission over random budgets: the result fits, and the next token or the next slot does not.
#[test]
fn admission_gives_the_largest_part_that_fits() {
    let mut random = Random::new(41);
    let (mut admitted, mut refusals, mut reductions) = (0, 0, 0);
    for _ in 0..4000 {
        let planner = tiny(PageLayout {
            page_tokens: 1 << random.below(4),
            pages_per_segment: random.up_to(5),
            min_segments: random.up_to(3),
        });
        let (slots, context) = (random.up_to(4), random.up_to(400));
        let (live_rows, snapshots, min_context) = (random.up_to(3), random.below(3), random.up_to(context));
        let request = SlotRequest { slots, context, live_rows, snapshots, min_context };
        let fixed = FixedBytes {
            weights: whole(random.below(20_000)),
            media: whole(random.below(3) * 1000),
            draft: whole(random.below(3) * 1000),
            load_staging: random.below(60_000),
            ..Default::default()
        };
        let budget = 20_000 + random.below(160_000);
        let limits =
            MemoryLimits { device_bytes: budget, host_available_bytes: budget, largest_allocation_bytes: budget };
        let at = |slots: u64, context: u64| planner.memory(&fixed, &SlotRequest { slots, context, ..request }).unwrap();
        match planner.admit(&fixed, &request, &limits).unwrap() {
            Admission::Refused { plan, .. } => {
                refusals += 1;
                assert_eq!(plan, at(1, min_context));
                assert!(plan.peak_bytes > budget);
            }
            Admission::Granted { slots: n, context: tokens, reduced, plan } => {
                admitted += 1;
                reductions += u32::from(reduced);
                assert!((1..=slots).contains(&n) && (min_context..=context).contains(&tokens));
                assert_eq!(plan, at(n, tokens));
                assert!(plan.peak_bytes <= budget);
                assert!(tokens == context || at(n, tokens + 1).peak_bytes > budget);
                assert!(n == slots || at(n + 1, min_context).peak_bytes > budget);
                assert_eq!(reduced, (n, tokens) != (slots, context));
            }
        }
    }
    assert!(admitted > 500 && refusals > 100 && reductions > 300, "{admitted} {refusals} {reductions}");
}

/// The largest dimensions that the geometry check accepts give an error and not a wrap.
#[test]
fn the_largest_dimensions_do_not_wrap() {
    let wide = 1 << 24;
    let g = Geometry { layers: 4096, kda_heads: 4, kda_head_dim: wide, kda_conv_taps: wide, ..tiny_geometry(false) };
    let kda: Vec<u32> = (1..4096).collect();
    let payload = StatePayload::new(&g, &schedule(&g, &kda, &[4096]), &StorageFormats::default());
    assert_eq!(payload, Err(Error::Overflow));
}
