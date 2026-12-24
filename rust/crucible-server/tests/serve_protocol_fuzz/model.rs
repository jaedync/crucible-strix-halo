//! The seeds of a case, and the model of the fake engine: each next token is a pure function of the output so far, so a
//! pause, a fork, an append or a second open cannot change a reply.
use crucible_chat::nemochonk::{ARGS, END_THINK, EOS, THINK, TOOL_CALLS};

pub const QWEN_EOS: i64 = 248046;
const QWEN_CALL: i64 = 248058;
const QWEN_CALL_END: i64 = 248059;
const QWEN_THINK: i64 = 248068;
const QWEN_THINK_END: i64 = 248069;
/// The words of the NemoChonk test vocabulary.
pub const WORD: i64 = 1000;
pub const WORDS: i64 = 200;
pub const FIXED: [&str; 4] = ["read", r#"{"path": "a.txt"}"#, "\n\nTime ", "is up."];

/// splitmix64
pub fn mix(a: u64, b: u64) -> u64 {
    let mut z = a.wrapping_add(b.wrapping_mul(0x9e37_79b9_7f4a_7c15)).wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(mix(seed, 0x5eed))
    }
    pub fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix(self.0, 1) % n
    }
    pub fn index(&mut self, n: usize) -> usize {
        self.below(n as u64) as usize
    }
    /// True once in n calls.
    pub fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Family {
    /// The prompt opens the thought, and a reply has one.
    Qwen,
    /// The model opens its thoughts, and it can open one again after an answer.
    Nemo,
    /// A completion that the test sends to the scheduler without HTTP.
    Peer,
}

/// The ID of an ASCII character in the synthetic Qwen vocabulary.
pub fn letter(c: char) -> i64 {
    match c {
        '\n' => 0,
        ' ' => 1,
        c => c as i64 - 0x21 + 2,
    }
}

#[derive(Clone, Debug)]
pub struct Script {
    pub family: Family,
    pub seed: u64,
    /// The prompt opened a thought.
    pub open: bool,
}

struct Phase {
    thinking: bool,
    /// The first position of this phase.
    start: usize,
    /// The thoughts so far.
    thoughts: u64,
}

impl Script {
    pub fn is_stop(&self, token: i64) -> bool {
        match self.family {
            Family::Qwen => token == QWEN_EOS,
            Family::Nemo => token == i64::from(EOS),
            Family::Peer => false,
        }
    }

    fn eos(&self) -> i64 {
        if self.family == Family::Qwen {
            QWEN_EOS
        } else {
            i64::from(EOS)
        }
    }

    fn end_think(&self) -> i64 {
        if self.family == Family::Qwen {
            QWEN_THINK_END
        } else {
            i64::from(END_THINK)
        }
    }

    fn phase(&self, output: &[i64]) -> Phase {
        let mut phase = Phase { thinking: self.open, start: 0, thoughts: 0 };
        for (n, token) in output.iter().enumerate() {
            if self.family == Family::Nemo && *token == i64::from(THINK) {
                phase = Phase { thinking: true, start: n + 1, thoughts: phase.thoughts + 1 };
            } else if *token == self.end_think() {
                phase = Phase { thinking: false, start: n + 1, ..phase };
            }
        }
        phase
    }

    fn word(&self, h: u64) -> i64 {
        match self.family {
            Family::Qwen if h.is_multiple_of(6) => letter(' '),
            Family::Qwen => letter(char::from(b'a' + (h % 26) as u8)),
            _ => WORD + (h % WORDS as u64) as i64,
        }
    }

    /// The next token after this output.
    pub fn next(&self, output: &[i64]) -> i64 {
        let last = output.last().copied().unwrap_or(-1);
        if self.family == Family::Peer {
            return 5000 + (mix(mix(self.seed, output.len() as u64), last as u64) % 900) as i64;
        }
        let phase = self.phase(output);
        let n = output.len() - phase.start;
        let h = mix(mix(self.seed, phase.thoughts), u64::from(phase.thinking));
        let word = self.word(mix(h, n as u64));
        if phase.thinking {
            return self.thought(h, n, word);
        }
        if output.is_empty() && self.family == Family::Nemo && !h.is_multiple_of(8) {
            return i64::from(THINK);
        }
        let length = 4 + (mix(h, 1) % 20) as usize;
        if n < length {
            return word;
        }
        let tail = match h % 3 {
            0 if self.family == Family::Nemo && phase.thoughts < 9 => vec![i64::from(THINK)],
            1 => self.call(),
            _ => vec![],
        };
        tail.get(n - length).copied().unwrap_or(self.eos())
    }

    /// Token n of a thought: a loop, a thought that never ends, one that writes its end of turn, or one that ends.
    fn thought(&self, h: u64, n: usize, word: i64) -> i64 {
        let length = 1 + (mix(h, 2) % 60) as usize;
        match mix(h, 3) % 6 {
            0 | 1 => self.word(mix(h, 100 + n as u64 % (1 + mix(h, 4) % 6))),
            2 => word,
            3 if n == length => self.eos(),
            3 if n < length + 40 => word,
            _ if n < length => word,
            _ => self.end_think(),
        }
    }

    fn call(&self) -> Vec<i64> {
        if self.family == Family::Nemo {
            return vec![i64::from(TOOL_CALLS), WORD + WORDS, i64::from(ARGS), WORD + WORDS + 1];
        }
        let text = "\n<function=read>\n<parameter=path>\na.txt\n</parameter>\n</function>\n";
        [QWEN_CALL].into_iter().chain(text.chars().map(letter)).chain([QWEN_CALL_END]).collect()
    }
}

/// The control tokens of the synthetic Qwen tokenizer.
pub const QWEN_CONTROLS: [(&str, i64); 7] = [
    ("<|endoftext|>", 248044),
    ("<|im_start|>", 248045),
    ("<|im_end|>", QWEN_EOS),
    ("<tool_call>", QWEN_CALL),
    ("</tool_call>", QWEN_CALL_END),
    ("<think>", QWEN_THINK),
    ("</think>", QWEN_THINK_END),
];
