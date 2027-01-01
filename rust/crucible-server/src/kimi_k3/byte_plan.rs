//! Memory of a Kimi K3 or K3.1 process: the exact sequence payload, the paged pool, the load and serve peaks, and the
//! largest request that fits. All counts are bytes unless the name says otherwise.
use super::checked_bytes::{align_up, ceil_divide, product, sum};
use super::geometry::{Geometry, Schedule};
use super::Error;

/// Each array of the pool and of a recurrent state starts on its own block of this size.
const PLANE_ALIGNMENT: u64 = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElementFormat {
    Fp32,
    Bf16,
    /// One byte for each element, and one FP32 scale for each row.
    Fp8Scaled,
}

impl ElementFormat {
    fn row_bytes(self, elements: u32) -> u64 {
        let elements = u64::from(elements);
        match self {
            Self::Fp32 => 4 * elements,
            Self::Bf16 => 2 * elements,
            Self::Fp8Scaled => elements + 4,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StorageFormats {
    pub kda_state: ElementFormat,
    pub conv_history: ElementFormat,
    pub latent: ElementFormat,
    pub extra_key: ElementFormat,
    pub index_key: ElementFormat,
    pub attn_res: ElementFormat,
}

impl Default for StorageFormats {
    fn default() -> Self {
        Self {
            kda_state: ElementFormat::Fp32,
            conv_history: ElementFormat::Fp32,
            latent: ElementFormat::Bf16,
            extra_key: ElementFormat::Bf16,
            index_key: ElementFormat::Bf16,
            attn_res: ElementFormat::Fp32,
        }
    }
}

/// The arrays of one layer, before the alignment.
#[derive(Clone, Copy, Debug)]
struct LayerBytes {
    /// The matrices and the convolution history of a KDA layer.
    recurrent: [u64; 2],
    /// The latent, extra key and index key of one token in a global layer.
    global_row: [u64; 3],
}

impl LayerBytes {
    fn new(g: &Geometry, formats: &StorageFormats) -> Result<Self, Error> {
        // A recurrent update reads what it wrote, so a scaled 8-bit row would collect its rounding error.
        for (name, format) in [("kda_state", formats.kda_state), ("conv_history", formats.conv_history)] {
            if format == ElementFormat::Fp8Scaled {
                return Err(Error::invalid("byte plan", format_args!("{name} cannot be FP8")));
            }
        }
        let [heads, d, past_taps] = [g.kda_heads, g.kda_head_dim, g.kda_conv_taps - 1].map(u64::from);
        let index_key = if g.has_dsa() { formats.index_key.row_bytes(g.index_head_dim) } else { 0 };
        Ok(Self {
            recurrent: [
                product(&[heads, d, formats.kda_state.row_bytes(g.kda_head_dim)])?,
                product(&[3, heads, past_taps, formats.conv_history.row_bytes(g.kda_head_dim)])?,
            ],
            global_row: [formats.latent.row_bytes(g.kv_rank), formats.extra_key.row_bytes(g.qk_extra_dim), index_key],
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StatePayload {
    /// KDA matrices and convolution histories of one sequence.
    pub recurrent_bytes: u64,
    /// Latent, extra key and index key of all global layers.
    pub global_bytes_per_token: u64,
    /// For each live row of one pass, and not for each token of the context.
    pub attn_res_bytes_per_row: u64,
}

impl StatePayload {
    pub fn new(g: &Geometry, s: &Schedule, formats: &StorageFormats) -> Result<Self, Error> {
        s.require_matches(g)?;
        let layer = LayerBytes::new(g, formats)?;
        Ok(Self {
            recurrent_bytes: product(&[s.kda_layers() as u64, sum(&layer.recurrent)?])?,
            global_bytes_per_token: product(&[s.global_layers() as u64, sum(&layer.global_row)?])?,
            attn_res_bytes_per_row: product(&[g.attn_res_rows(), formats.attn_res.row_bytes(g.hidden)])?,
        })
    }

    pub fn sequence_bytes(&self, tokens: u64) -> Result<u64, Error> {
        sum(&[self.recurrent_bytes, product(&[self.global_bytes_per_token, tokens])?])
    }
}

/// Bytes of a pack at an average rate in thousandths of a bit for each weight, rounded up. This is for a budget before
/// the pack is made. Use the bytes of the manifest when a pack exists.
pub fn weight_bytes_at_rate(weights: u64, milli_bpw: u64) -> Result<u64, Error> {
    if milli_bpw == 0 {
        return Err(Error::invalid("byte plan", "milli_bpw must be positive"));
    }
    ceil_divide(product(&[weights, milli_bpw])?, 8000)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PageLayout {
    pub page_tokens: u64,
    pub pages_per_segment: u64,
    pub min_segments: u64,
}

impl Default for PageLayout {
    fn default() -> Self {
        Self { page_tokens: 64, pages_per_segment: 512, min_segments: 2 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PagedState {
    /// Payload of one page over all global layers.
    pub page_bytes: u64,
    /// One allocation, with each plane aligned.
    pub segment_bytes: u64,
    pub pages_per_slot: u64,
    /// All slots take pages from one pool.
    pub segments: u64,
    pub pool_bytes: u64,
    pub recurrent_slot_bytes: u64,
    pub recurrent_bytes: u64,
}

/// Weights that stay in memory. The load plan gives the largest allocation, which is zero only for a zero total.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Resident {
    pub total: u64,
    pub largest_allocation: u64,
}

/// Bytes that do not depend on the request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FixedBytes {
    pub weights: Resident,
    /// A vision tower: zero unless the process loads it.
    pub media: Resident,
    /// A draft model: zero unless the process loads it.
    pub draft: Resident,
    /// One allocation that is in use only while the weights load.
    pub load_staging: u64,
    /// One allocation that is in use only after the load.
    pub prefill_scratch: u64,
    // Budgets for memory that other code takes in parts.
    pub host_reserve: u64,
    pub conversation_cache: u64,
    pub other_reserve: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotRequest {
    pub slots: u64,
    /// Tokens for each slot.
    pub context: u64,
    /// Rows of the widest pass over all slots.
    pub live_rows: u64,
    /// Saved recurrent states, without their pages.
    pub snapshots: u64,
    pub min_context: u64,
}

impl Default for SlotRequest {
    fn default() -> Self {
        Self { slots: 1, context: 0, live_rows: 1, snapshots: 0, min_context: 1 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryPlan {
    pub state: PagedState,
    pub attn_res_bytes: u64,
    pub snapshot_bytes: u64,
    pub load_peak_bytes: u64,
    pub serve_peak_bytes: u64,
    pub peak_bytes: u64,
    pub largest_allocation_bytes: u64,
}

/// On unified memory the device and the host share one memory, so each of the first two limits must hold the whole plan.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryLimits {
    pub device_bytes: u64,
    pub host_available_bytes: u64,
    pub largest_allocation_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Admission {
    /// The largest part of the request that fits. `reduced`: fewer slots or less context than the request.
    Granted { slots: u64, context: u64, reduced: bool, plan: MemoryPlan },
    /// One slot of the smallest context does not fit. `plan` is the plan of that slot.
    Refused { plan: MemoryPlan, reason: String },
}

/// Plans the memory of one geometry, schedule and storage layout.
#[derive(Clone, Copy, Debug)]
pub struct Planner {
    layer: LayerBytes,
    payload: StatePayload,
    kda_layers: u64,
    global_layers: u64,
    max_positions: u64,
    pages: PageLayout,
}

impl Planner {
    pub fn new(g: &Geometry, s: &Schedule, formats: &StorageFormats, pages: PageLayout) -> Result<Self, Error> {
        if [pages.page_tokens, pages.pages_per_segment, pages.min_segments].contains(&0) {
            return Err(Error::invalid("byte plan", "each page layout value must be positive"));
        }
        Ok(Self {
            payload: StatePayload::new(g, s, formats)?,
            layer: LayerBytes::new(g, formats)?,
            kda_layers: s.kda_layers() as u64,
            global_layers: s.global_layers() as u64,
            max_positions: g.max_positions.into(),
            pages,
        })
    }

    pub fn payload(&self) -> StatePayload {
        self.payload
    }

    pub fn paged_state(&self, slots: u64, context: u64) -> Result<PagedState, Error> {
        if slots == 0 {
            return Err(Error::invalid("byte plan", "slots must be positive"));
        }
        self.check_context(context)?;
        let PageLayout { page_tokens, pages_per_segment, min_segments } = self.pages;
        let segment_tokens = product(&[page_tokens, pages_per_segment])?;
        let mut segment_layer = 0;
        for row_bytes in self.layer.global_row {
            segment_layer = sum(&[segment_layer, align_up(product(&[row_bytes, segment_tokens])?, PLANE_ALIGNMENT)?])?;
        }
        let segment_bytes = product(&[self.global_layers, segment_layer])?;
        let pages_per_slot = ceil_divide(context, page_tokens)?;
        let segments = ceil_divide(product(&[pages_per_slot, slots])?, pages_per_segment)?.max(min_segments);
        let [matrix, history] = self.layer.recurrent;
        let recurrent_layer = sum(&[align_up(matrix, PLANE_ALIGNMENT)?, align_up(history, PLANE_ALIGNMENT)?])?;
        let recurrent_slot_bytes = product(&[self.kda_layers, recurrent_layer])?;
        Ok(PagedState {
            page_bytes: product(&[self.payload.global_bytes_per_token, page_tokens])?,
            segment_bytes,
            pages_per_slot,
            segments,
            pool_bytes: product(&[segments, segment_bytes])?,
            recurrent_slot_bytes,
            recurrent_bytes: product(&[recurrent_slot_bytes, slots])?,
        })
    }

    pub fn memory(&self, fixed: &FixedBytes, request: &SlotRequest) -> Result<MemoryPlan, Error> {
        if request.live_rows == 0 {
            return Err(Error::invalid("byte plan", "live_rows must be positive"));
        }
        for (name, part) in [("weights", fixed.weights), ("media", fixed.media), ("draft", fixed.draft)] {
            if part.largest_allocation > part.total || (part.largest_allocation == 0) != (part.total == 0) {
                let why = "must be in 1..total, and zero only when the total is zero";
                return Err(Error::invalid("byte plan", format_args!("the largest allocation of {name} {why}")));
            }
        }
        let state = self.paged_state(request.slots, request.context)?;
        let attn_res_bytes =
            align_up(product(&[self.payload.attn_res_bytes_per_row, request.live_rows])?, PLANE_ALIGNMENT)?;
        let snapshot_bytes = product(&[state.recurrent_slot_bytes, request.snapshots])?;
        let always = sum(&[
            fixed.weights.total,
            fixed.media.total,
            fixed.draft.total,
            fixed.host_reserve,
            fixed.conversation_cache,
            fixed.other_reserve,
        ])?;
        // The staging copy ends before the pool starts, so the two peaks do not add.
        let load_peak_bytes = sum(&[always, fixed.load_staging])?;
        let sequence_bytes = [state.pool_bytes, state.recurrent_bytes, attn_res_bytes, snapshot_bytes];
        let serve_peak_bytes = sum(&[always, fixed.prefill_scratch, sum(&sequence_bytes)?])?;
        let allocations = [
            fixed.weights.largest_allocation,
            fixed.media.largest_allocation,
            fixed.draft.largest_allocation,
            fixed.load_staging,
            fixed.prefill_scratch,
            state.segment_bytes,
            state.recurrent_slot_bytes,
        ];
        Ok(MemoryPlan {
            state,
            attn_res_bytes,
            snapshot_bytes,
            load_peak_bytes,
            serve_peak_bytes,
            peak_bytes: load_peak_bytes.max(serve_peak_bytes),
            largest_allocation_bytes: allocations.into_iter().fold(attn_res_bytes, u64::max),
        })
    }

    /// The largest part of the request that fits. The context goes down first, to `min_context`, and then the slots go
    /// down. The request is refused when one slot of `min_context` does not fit.
    pub fn admit(&self, fixed: &FixedBytes, request: &SlotRequest, limits: &MemoryLimits) -> Result<Admission, Error> {
        if request.min_context == 0 || request.min_context > request.context {
            return Err(Error::invalid("byte plan", "min_context must be in 1..context"));
        }
        // Before the search: a context that the model does not have is an error for each amount of memory.
        self.check_context(request.context)?;
        let budget = limits.device_bytes.min(limits.host_available_bytes);
        let at = |slots: u64, context: u64| self.memory(fixed, &SlotRequest { slots, context, ..*request });
        let fits = |plan: &MemoryPlan| {
            plan.peak_bytes <= budget && plan.largest_allocation_bytes <= limits.largest_allocation_bytes
        };
        let mut slots = request.slots;
        if !fits(&at(slots, request.min_context)?) {
            let plan = at(1, request.min_context)?;
            if !fits(&plan) {
                return Ok(Admission::Refused { plan, reason: shortfall(&plan, request.min_context, budget, limits) });
            }
            slots = last_that_fits(1, slots - 1, |slots| Ok(fits(&at(slots, request.min_context)?)))?;
        }
        let context = last_that_fits(request.min_context, request.context, |context| Ok(fits(&at(slots, context)?)))?;
        let reduced = (slots, context) != (request.slots, request.context);
        Ok(Admission::Granted { slots, context, reduced, plan: at(slots, context)? })
    }

    fn check_context(&self, context: u64) -> Result<(), Error> {
        if (1..=self.max_positions).contains(&context) {
            return Ok(());
        }
        Err(Error::invalid("byte plan", format_args!("the context must be in 1..{}", self.max_positions)))
    }
}

fn shortfall(plan: &MemoryPlan, min_context: u64, budget: u64, limits: &MemoryLimits) -> String {
    if plan.peak_bytes > budget {
        let needed = plan.peak_bytes;
        return format!("one slot of {min_context} tokens needs {needed} bytes and the limit is {budget}");
    }
    let (largest, limit) = (plan.largest_allocation_bytes, limits.largest_allocation_bytes);
    format!("one allocation of {largest} bytes is larger than the limit of {limit}")
}

/// The last value in `low..=high` that fits. `low` fits, and no plan gets smaller when its slots or its context grow.
fn last_that_fits(mut low: u64, mut high: u64, fits: impl Fn(u64) -> Result<bool, Error>) -> Result<u64, Error> {
    while low < high {
        let middle = high - (high - low) / 2;
        if fits(middle)? {
            low = middle;
        } else {
            high = middle - 1;
        }
    }
    Ok(low)
}
