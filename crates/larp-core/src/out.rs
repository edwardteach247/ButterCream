//! Lines for the console that cannot fail (`02-larpcity` `#2755`).
//!
//! Standard `println!` / `eprintln!` panic when writing fails (a closed pipe
//! from a launcher or a full disk). Most lines are emitted from hooks called
//! by the title (`extern "system"`), which cannot unwind, so a print panic
//! aborts the game. Lines written through this module drop I/O errors instead.

use std::fmt::Arguments;
use std::io::Write;

/// Writes `line` followed by `\n` to `to`; drops any I/O error.
pub fn line(to: &mut impl Write, line: Arguments<'_>) {
    let _ = to.write_fmt(format_args!("{line}\n"));
}

/// Writes `text` to `to` without a trailing newline; drops any I/O error.
pub fn text(to: &mut impl Write, text: Arguments<'_>) {
    let _ = to.write_fmt(text);
}

/// Writes a line to stdout without panicking on write failure.
pub fn stdout(line_: Arguments<'_>) {
    line(&mut std::io::stdout().lock(), line_);
}

/// Writes a line to stderr without panicking on write failure.
pub fn stderr(line_: Arguments<'_>) {
    line(&mut std::io::stderr().lock(), line_);
}

/// Writes text to stderr without a trailing newline and without panicking.
pub fn stderr_text(text_: Arguments<'_>) {
    text(&mut std::io::stderr().lock(), text_);
}

#[cfg(test)]
mod tests {
    use super::{line, text};
    use std::io::{Error, ErrorKind, Write};

    struct Closed;

    impl Write for Closed {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(Error::new(ErrorKind::BrokenPipe, "the pipe is being closed"))
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Err(Error::new(ErrorKind::BrokenPipe, "the pipe is being closed"))
        }
    }

    #[test]
    fn broken_pipe_line_is_dropped_without_panicking() {
        assert!(std::panic::catch_unwind(|| writeln!(Closed, "test {}", 1).unwrap()).is_err());
        line(&mut Closed, format_args!("test {}", 1));
        text(&mut Closed, format_args!("larp: unhandled {:#x}", 0xc000_0005u32));
    }
}
