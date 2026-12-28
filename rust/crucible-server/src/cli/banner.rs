//! Interactive 5D Blueprint plate terminal banner (stderr only).
//!
//! Never writes to stdout. Emits nothing unless stderr is an interactive terminal
//! and `CRUCIBLE_NO_BANNER` is not truthy. Respects `NO_COLOR`, `TERM=dumb`, and
//! terminal width (`COLUMNS` or `TIOCGWINSZ` on stderr).

use std::borrow::Cow;
use std::ffi::{OsStr, OsString};
use std::io::{IsTerminal, Write};

/// Embedded 5D Blueprint plate terminal art (zero runtime disk reads).
pub const TERMINAL_ANS: &str = include_str!("../../assets/brand/terminal.ans");
pub const TERMINAL_TXT: &str = include_str!("../../assets/brand/terminal.txt");
pub const MARK_TXT: &str = include_str!("../../assets/brand/mark.txt");

/// Minimum column width for the full 78-column 5D banner.
pub const FULL_BANNER_MIN_WIDTH: usize = 78;

/// Environment variable that disables the interactive CLI banner when truthy.
pub const NO_BANNER_ENV: &str = "CRUCIBLE_NO_BANNER";

/// Pure inputs for selecting the interactive terminal banner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BannerContext<'a> {
    pub is_tty: bool,
    pub no_banner: Option<&'a str>,
    pub no_color: Option<&'a OsStr>,
    pub term: Option<&'a str>,
    pub width: Option<usize>,
}

fn env_truthy(val: Option<&str>) -> bool {
    let Some(v) = val.map(str::trim) else { return false };
    !v.is_empty() && !matches!(v.to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off")
}

fn plain_mode(no_color: Option<&OsStr>, term: Option<&str>) -> bool {
    // https://no-color.org: any non-empty NO_COLOR (including non-UTF-8 bytes) disables ANSI color.
    let no_color_set = no_color.is_some_and(|v| !v.is_empty());
    let dumb_term = term.is_some_and(|v| v.trim().eq_ignore_ascii_case("dumb"));
    no_color_set || dumb_term
}

/// Parse a positive column count from a `COLUMNS` environment value.
pub fn parse_columns(raw: Option<&str>) -> Option<usize> {
    raw.and_then(|v| v.trim().parse::<usize>().ok()).filter(|&cols| cols > 0)
}

/// Resolve terminal column width, preferring explicit `COLUMNS` over an ioctl probe.
pub fn resolve_width(columns_env: Option<&str>, probed_width: Option<usize>) -> Option<usize> {
    parse_columns(columns_env).or_else(|| probed_width.filter(|&cols| cols > 0))
}

/// Select the banner text for the given terminal context, or `None` when suppressed.
pub fn render(ctx: BannerContext<'_>) -> Option<Cow<'static, str>> {
    if !ctx.is_tty || env_truthy(ctx.no_banner) {
        return None;
    }
    if ctx.width.is_some_and(|cols| cols < FULL_BANNER_MIN_WIDTH) {
        return Some(Cow::Owned(format!("{MARK_TXT}Crucible\n")));
    }
    if plain_mode(ctx.no_color, ctx.term) {
        Some(Cow::Borrowed(TERMINAL_TXT))
    } else {
        Some(Cow::Borrowed(TERMINAL_ANS))
    }
}

/// Select the banner text using a raw OS environment lookup closure and optional probed width.
pub fn render_for_env<F: Fn(&str) -> Option<OsString>>(
    is_tty: bool,
    get_env_os: F,
    probed_width: Option<usize>,
) -> Option<Cow<'static, str>> {
    if !is_tty {
        return None;
    }
    let no_banner = get_env_os(NO_BANNER_ENV).and_then(|v| v.into_string().ok());
    let no_color = get_env_os("NO_COLOR");
    let term = get_env_os("TERM").and_then(|v| v.into_string().ok());
    let columns = get_env_os("COLUMNS").and_then(|v| v.into_string().ok());
    render(BannerContext {
        is_tty,
        no_banner: no_banner.as_deref(),
        no_color: no_color.as_deref(),
        term: term.as_deref(),
        width: resolve_width(columns.as_deref(), probed_width),
    })
}

fn write_banner<W: Write>(writer: &mut W, text: &str) -> bool {
    writer.write_all(text.as_bytes()).is_ok() && writer.flush().is_ok()
}

/// Write the rendered banner to `writer` when interactive; returns true if bytes were written.
pub fn write_if_interactive<W: Write>(writer: &mut W, ctx: BannerContext<'_>) -> bool {
    render(ctx).is_some_and(|text| write_banner(writer, &text))
}

/// Render from raw OS environment values and write to `writer` when interactive.
pub fn write_for_env<W: Write, F: Fn(&str) -> Option<OsString>>(
    writer: &mut W,
    is_tty: bool,
    get_env_os: F,
    probed_width: Option<usize>,
) -> bool {
    render_for_env(is_tty, get_env_os, probed_width).is_some_and(|text| write_banner(writer, &text))
}

/// Probe stderr terminal column width via `TIOCGWINSZ`, returning `None` when unavailable.
#[cfg(unix)]
pub fn probe_stderr_columns() -> Option<usize> {
    // SAFETY: `ws` is a zero-initialized POD `libc::winsize`, and `TIOCGWINSZ` on standard
    // `STDERR_FILENO` (fd 2) only populates `ws` when stderr refers to a terminal.
    unsafe {
        let mut ws: libc::winsize = std::mem::zeroed();
        if libc::ioctl(libc::STDERR_FILENO, libc::TIOCGWINSZ, &mut ws) == 0 && ws.ws_col > 0 {
            Some(ws.ws_col as usize)
        } else {
            None
        }
    }
}

/// Non-Unix fallback for stderr terminal column probing.
#[cfg(not(unix))]
pub fn probe_stderr_columns() -> Option<usize> {
    None
}

/// Emit the banner to stderr if stderr (and optionally stdout) is an interactive terminal.
pub fn print_to_stderr_if_tty(require_stdout_tty: bool) {
    let is_tty = std::io::stderr().is_terminal() && (!require_stdout_tty || std::io::stdout().is_terminal());
    if !is_tty {
        return;
    }
    let mut err = std::io::stderr().lock();
    let _ = write_for_env(&mut err, true, |k| std::env::var_os(k), probe_stderr_columns());
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::io;

    fn strip_ansi(text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut chars = text.chars().peekable();
        while let Some(ch) = chars.next() {
            if ch == '\x1b' && chars.peek() == Some(&'[') {
                chars.next();
                for c in chars.by_ref() {
                    if c == 'm' {
                        break;
                    }
                }
            } else {
                out.push(ch);
            }
        }
        out
    }

    fn max_display_cols(text: &str) -> usize {
        strip_ansi(text).lines().map(|line| line.chars().count()).max().unwrap_or(0)
    }

    fn ctx(is_tty: bool) -> BannerContext<'static> {
        BannerContext { is_tty, no_banner: None, no_color: None, term: None, width: None }
    }

    struct BrokenPipeWriter;

    impl Write for BrokenPipeWriter {
        fn write(&mut self, _buf: &[u8]) -> io::Result<usize> {
            Err(io::Error::new(io::ErrorKind::BrokenPipe, "broken pipe"))
        }

        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::new(io::ErrorKind::BrokenPipe, "broken pipe"))
        }
    }

    #[test]
    fn embedded_assets_match_5d_blueprint_constraints() {
        assert!(TERMINAL_ANS.contains('\x1b'), "color asset must contain ANSI escapes");
        assert!(TERMINAL_ANS.contains("C R U C I B L E"));
        assert!(!TERMINAL_TXT.contains('\x1b'), "plain asset must have zero ANSI escapes");
        assert!(TERMINAL_TXT.contains("C R U C I B L E"));
        assert!(!MARK_TXT.contains('\x1b'), "compact mark must have zero ANSI escapes");
        assert_eq!(max_display_cols(TERMINAL_ANS), FULL_BANNER_MIN_WIDTH);
        assert_eq!(max_display_cols(TERMINAL_TXT), FULL_BANNER_MIN_WIDTH);
        assert!(max_display_cols(MARK_TXT) <= 16);
    }

    #[test]
    fn non_tty_never_emits_banner() {
        assert_eq!(render(ctx(false)), None);
        let mut c = ctx(false);
        c.width = Some(120);
        assert_eq!(render(c), None);
    }

    #[test]
    fn interactive_tty_emits_full_color_banner_when_wide_or_unknown() {
        assert_eq!(render(ctx(true)).as_deref(), Some(TERMINAL_ANS));

        let mut exact = ctx(true);
        exact.width = Some(78);
        assert_eq!(render(exact).as_deref(), Some(TERMINAL_ANS));

        let mut wide = ctx(true);
        wide.width = Some(100);
        let rendered = render(wide).expect("wide TTY renders full banner");
        assert_eq!(rendered.as_ref(), TERMINAL_ANS);
        assert!(rendered.contains('\x1b'));
    }

    #[test]
    fn crucible_no_banner_env_suppresses_output() {
        for truthy in ["1", "true", "TRUE", "yes", " 1 "] {
            let mut c = ctx(true);
            c.no_banner = Some(truthy);
            assert_eq!(render(c), None, "CRUCIBLE_NO_BANNER={truthy:?} must suppress banner");
        }
        for falsey in ["", "0", "false", "no", "off", "   "] {
            let mut c = ctx(true);
            c.no_banner = Some(falsey);
            assert_eq!(
                render(c).as_deref(),
                Some(TERMINAL_ANS),
                "CRUCIBLE_NO_BANNER={falsey:?} must keep banner"
            );
        }
    }

    #[test]
    fn no_color_follows_standard_empty_vs_non_empty() {
        // https://no-color.org: empty string does NOT disable color.
        let mut empty = ctx(true);
        empty.no_color = Some(OsStr::new(""));
        assert_eq!(render(empty).as_deref(), Some(TERMINAL_ANS));

        for val in ["1", "0", "true", "anything"] {
            let mut c = ctx(true);
            c.no_color = Some(OsStr::new(val));
            let out = render(c).expect("NO_COLOR still emits plain banner");
            assert_eq!(out.as_ref(), TERMINAL_TXT);
            assert!(!out.contains('\x1b'), "NO_COLOR={val:?} must emit zero ANSI escapes");
        }
    }

    #[cfg(unix)]
    #[test]
    fn non_utf8_non_empty_no_color_disables_ansi() {
        use std::os::unix::ffi::{OsStrExt, OsStringExt};

        let raw = OsStr::from_bytes(&[0xff]);
        let mut c = ctx(true);
        c.no_color = Some(raw);
        let direct = render(c).expect("non-UTF-8 NO_COLOR still emits plain banner");
        assert_eq!(direct.as_ref(), TERMINAL_TXT);
        assert!(!direct.contains('\x1b'));

        let env_out = render_for_env(
            true,
            |k| (k == "NO_COLOR").then(|| OsString::from_vec(vec![0xff])),
            Some(100),
        )
        .expect("render_for_env must honor non-UTF-8 NO_COLOR");
        assert_eq!(env_out.as_ref(), TERMINAL_TXT);
        assert!(!env_out.contains('\x1b'));
    }

    #[test]
    fn term_dumb_uses_plain_banner_without_ansi() {
        for term in ["dumb", "DUMB", " dumb "] {
            let mut c = ctx(true);
            c.term = Some(term);
            let out = render(c).expect("TERM=dumb emits plain banner");
            assert_eq!(out.as_ref(), TERMINAL_TXT);
            assert!(!out.contains('\x1b'));
        }
        let mut xterm = ctx(true);
        xterm.term = Some("xterm-256color");
        assert_eq!(render(xterm).as_deref(), Some(TERMINAL_ANS));
    }

    #[test]
    fn narrow_terminal_uses_compact_mark_and_single_line_title() {
        for cols in [40usize, 60, 77] {
            let mut c = ctx(true);
            c.width = Some(cols);
            let out = render(c).expect("narrow TTY renders compact banner");
            assert!(!out.contains('\x1b'), "compact banner must have zero ANSI escapes");
            assert!(out.starts_with(MARK_TXT), "compact banner must include mark.txt");
            assert!(out.ends_with("Crucible\n"), "compact banner must end with Crucible title");
            assert!(max_display_cols(&out) <= cols);
        }
    }

    #[test]
    fn width_resolution_prefers_valid_columns_over_probe() {
        assert_eq!(parse_columns(None), None);
        assert_eq!(parse_columns(Some("")), None);
        assert_eq!(parse_columns(Some("0")), None);
        assert_eq!(parse_columns(Some("abc")), None);
        assert_eq!(parse_columns(Some(" 60 ")), Some(60));
        assert_eq!(resolve_width(Some("60"), Some(120)), Some(60));
        assert_eq!(resolve_width(Some("0"), Some(100)), Some(100));
        assert_eq!(resolve_width(None, Some(0)), None);
        assert_eq!(resolve_width(None, None), None);
    }

    #[test]
    fn render_for_env_reads_standard_and_crucible_env_vars() {
        let env: HashMap<&str, OsString> = HashMap::from([("COLUMNS", OsString::from("60"))]);
        let narrow = render_for_env(true, |k| env.get(k).cloned(), Some(120)).expect("narrow render");
        assert!(narrow.starts_with(MARK_TXT));

        let env_wide_nc: HashMap<&str, OsString> =
            HashMap::from([("COLUMNS", OsString::from("100")), ("NO_COLOR", OsString::from("1"))]);
        let plain = render_for_env(true, |k| env_wide_nc.get(k).cloned(), Some(60)).expect("wide plain render");
        assert_eq!(plain.as_ref(), TERMINAL_TXT);
        assert!(!plain.contains('\x1b'));

        let env_off: HashMap<&str, OsString> = HashMap::from([(NO_BANNER_ENV, OsString::from("1"))]);
        assert_eq!(render_for_env(true, |k| env_off.get(k).cloned(), Some(100)), None);
    }

    #[test]
    fn write_if_interactive_and_write_for_env_write_only_to_target_buffer() {
        let mut stderr_buf = Vec::new();
        assert!(!write_if_interactive(&mut stderr_buf, ctx(false)));
        assert!(stderr_buf.is_empty());

        let mut wide = ctx(true);
        wide.width = Some(100);
        assert!(write_if_interactive(&mut stderr_buf, wide));
        assert_eq!(String::from_utf8(stderr_buf).unwrap(), TERMINAL_ANS);

        let mut env_buf = Vec::new();
        assert!(!write_for_env(&mut env_buf, false, |_| None, Some(100)));
        assert!(env_buf.is_empty());
        assert!(write_for_env(&mut env_buf, true, |_| None, Some(100)));
        assert_eq!(String::from_utf8(env_buf).unwrap(), TERMINAL_ANS);
    }

    #[test]
    fn broken_pipe_write_returns_false_without_panicking() {
        let mut writer = BrokenPipeWriter;
        assert!(!write_if_interactive(&mut writer, ctx(true)));
        assert!(!write_for_env(&mut writer, true, |_| None, Some(100)));
    }
}
