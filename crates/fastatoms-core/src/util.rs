pub mod text {
    use std::fs;
    use std::path::Path;

    use crate::error::{FastAtomsError, Result};

    pub fn read_text_file(path: &Path) -> Result<String> {
        fs::read_to_string(path)
            .map_err(|_| FastAtomsError::runtime(format!("cannot open '{}' for reading", path.display())))
    }

    pub fn write_text_file(path: &Path, text: &str) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        fs::write(path, text.as_bytes()).map_err(|_| {
            FastAtomsError::runtime(format!("cannot open or write '{}'", path.display()))
        })
    }

    pub fn split_lines(text: &str) -> Vec<String> {
        let mut lines: Vec<String> = text
            .split('\n')
            .map(|line| line.strip_suffix('\r').unwrap_or(line).to_string())
            .collect();
        if lines.last().is_some_and(|last| last.is_empty()) {
            lines.pop();
        }
        lines
    }

    pub fn split_whitespace(text: &str) -> Vec<String> {
        text.split_whitespace().map(str::to_string).collect()
    }

    pub fn trim(text: &str) -> &str {
        text.trim()
    }

    pub fn lowercase(text: &str) -> String {
        text.to_ascii_lowercase()
    }

    pub fn uppercase(text: &str) -> String {
        text.to_ascii_uppercase()
    }

    pub fn canonical_key(text: &str) -> String {
        text.chars()
            .filter(|&c| c != '-' && c != '_' && c != ' ')
            .map(|c| c.to_ascii_lowercase())
            .collect()
    }

    pub fn contains_ignore_case(haystack: &str, needle: &str) -> bool {
        if needle.is_empty() {
            return true;
        }
        haystack
            .to_ascii_lowercase()
            .contains(&needle.to_ascii_lowercase())
    }

    /// Extract every floating-point number in `text`, including concatenated
    /// fixed-width numbers such as `-1234.5-6789.0` without whitespace.
    pub fn scan_numbers(text: &str) -> Vec<f64> {
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut i = 0;
        let mut values = Vec::new();

        while i < n {
            while i < n
                && !bytes[i].is_ascii_digit()
                && bytes[i] != b'+'
                && bytes[i] != b'-'
                && bytes[i] != b'.'
            {
                i += 1;
            }
            if i >= n {
                break;
            }

            let start = i;
            let mut pos = i;
            if bytes[pos] == b'+' || bytes[pos] == b'-' {
                pos += 1;
            }
            let mut digits_before_dot = false;
            while pos < n && bytes[pos].is_ascii_digit() {
                digits_before_dot = true;
                pos += 1;
            }
            let mut digits_after_dot = false;
            if pos < n && bytes[pos] == b'.' {
                pos += 1;
                while pos < n && bytes[pos].is_ascii_digit() {
                    digits_after_dot = true;
                    pos += 1;
                }
            }
            if !digits_before_dot && !digits_after_dot {
                i += 1;
                continue;
            }
            // Optional exponent part.
            if pos < n && (bytes[pos] == b'e' || bytes[pos] == b'E') {
                let exp_start = pos;
                pos += 1;
                if pos < n && (bytes[pos] == b'+' || bytes[pos] == b'-') {
                    pos += 1;
                }
                let mut exp_digits = false;
                while pos < n && bytes[pos].is_ascii_digit() {
                    exp_digits = true;
                    pos += 1;
                }
                if !exp_digits {
                    pos = exp_start;
                }
            }

            if let Ok(val) = text[start..pos].parse::<f64>() {
                values.push(val);
                i = pos;
            } else {
                i += 1;
            }
        }
        values
    }

    pub fn find_last_line(lines: &[String], needle: &str) -> Option<usize> {
        lines.iter().rposition(|line| line.contains(needle))
    }

    pub fn find_line(lines: &[String], needle: &str, from: usize) -> Option<usize> {
        lines
            .iter()
            .enumerate()
            .skip(from)
            .find_map(|(idx, line)| line.contains(needle).then_some(idx))
    }

    pub fn tail(text: &str, max_lines: usize) -> String {
        let lines = split_lines(text);
        let start = lines.len().saturating_sub(max_lines);
        let mut out = String::new();
        for line in &lines[start..] {
            out.push_str(line);
            out.push('\n');
        }
        out
    }

    /// Format a double matching C++ `std::ostringstream << std::setprecision(precision)`
    /// (`%.*g` general format) and ensure a decimal point or exponent for Fortran parsers.
    pub fn format_real(value: f64, precision: usize) -> String {
        if value.is_nan() {
            return "NaN".to_string();
        }
        let mut text = format_general(value, precision.max(1));
        if !text.contains('.') && !text.contains('e') && !text.contains('E') && !text.contains('n') && !text.contains('N') {
            text.push_str(".0");
        }
        text
    }

    /// General significant-digit formatting equivalent to C/C++ `%.*g` / `setprecision(p)`.
    pub fn format_general(value: f64, sig_digits: usize) -> String {
        if value.is_nan() {
            return "nan".to_string();
        }
        if value.is_infinite() {
            return if value.is_sign_positive() {
                "inf".to_string()
            } else {
                "-inf".to_string()
            };
        }
        if value == 0.0 {
            return if value.is_sign_negative() {
                "-0".to_string()
            } else {
                "0".to_string()
            };
        }

        let p = sig_digits.max(1);
        let sign = if value < 0.0 { "-" } else { "" };
        let abs = value.abs();
        let exp10 = abs.log10().floor() as isize;

        // Scientific formatting matches C printf `%.*g`: use scientific if exp < -4 or exp >= p
        let sci_raw = format!("{:.*}", p - 1, abs / 10f64.powi(exp10 as i32));
        // Handle rounding up to 10.000... (e.g. 9.999999 -> 10.0)
        let (mantissa_str, final_exp) = if sci_raw.starts_with("10") {
            (format!("{:.*}", p - 1, 1.0), exp10 + 1)
        } else {
            (sci_raw, exp10)
        };

        if final_exp < -4 || final_exp >= p as isize {
            let trimmed = trim_fraction_zeros(&mantissa_str);
            format!("{}{}e{:+03}", sign, trimmed, final_exp)
        } else {
            let decimals = (p as isize - 1 - final_exp).max(0) as usize;
            let fixed = format!("{:.*}", decimals, abs);
            let trimmed = trim_fraction_zeros(&fixed);
            format!("{}{}", sign, trimmed)
        }
    }

    fn trim_fraction_zeros(s: &str) -> String {
        if let Some(dot) = s.find('.') {
            let trimmed = s.trim_end_matches('0');
            if trimmed.len() == dot + 1 {
                trimmed[..dot].to_string()
            } else {
                trimmed.to_string()
            }
        } else {
            s.to_string()
        }
    }
}

pub mod process {
    use std::collections::HashMap;
    use std::env;
    use std::fs::{self, File};
    use std::io::{Read, Write};
    use std::path::{Path, PathBuf};
    use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::thread;
    use std::time::{Duration, Instant};

    use crate::error::{FastAtomsError, Result};
    use crate::util::text::{read_text_file, trim};

    const MAX_TAIL_BYTES: usize = 64 * 1024;
    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

    #[derive(Clone, Debug, Default)]
    pub struct ProcessOptions {
        pub working_directory: PathBuf,
        pub environment: Vec<(String, String)>,
        pub log_path: PathBuf,
        pub timeout_seconds: f64,
    }

    #[derive(Clone, Debug)]
    pub struct ProcessResult {
        pub exit_code: i32,
        pub timed_out: bool,
        pub signalled: bool,
        pub signal_number: i32,
        pub log_path: PathBuf,
        pub log_tail: String,
    }

    impl Default for ProcessResult {
        fn default() -> Self {
            Self {
                exit_code: -1,
                timed_out: false,
                signalled: false,
                signal_number: 0,
                log_path: PathBuf::new(),
                log_tail: String::new(),
            }
        }
    }

    impl ProcessResult {
        pub fn ok(&self) -> bool {
            self.exit_code == 0 && !self.timed_out && !self.signalled
        }

        pub fn status_string(&self) -> String {
            if self.timed_out {
                "timed out".to_string()
            } else if self.signalled {
                format!("killed by signal {}", self.signal_number)
            } else {
                format!("exit code {}", self.exit_code)
            }
        }
    }

    fn make_temporary_log_path() -> PathBuf {
        let n = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        env::temp_dir().join(format!("fastatoms-{}-{}.log", pid, n))
    }

    fn read_tail(path: &Path) -> String {
        let Ok(meta) = fs::metadata(path) else {
            return String::new();
        };
        let size = meta.len() as usize;
        let Ok(text) = read_text_file(path) else {
            return String::new();
        };
        if size > MAX_TAIL_BYTES && text.len() > MAX_TAIL_BYTES {
            let start = text.floor_char_boundary(text.len() - MAX_TAIL_BYTES);
            format!(
                "... ({} earlier bytes omitted)\n{}",
                size - MAX_TAIL_BYTES,
                &text[start..]
            )
        } else {
            text
        }
    }

    pub fn environment_value(name: &str, fallback: &str) -> String {
        match env::var(name) {
            Ok(v) if !v.is_empty() => v,
            _ => fallback.to_string(),
        }
    }

    pub fn first_environment_value(names: &[String], fallback: &str) -> String {
        for name in names {
            let val = environment_value(name, "");
            if !val.is_empty() {
                return val;
            }
        }
        fallback.to_string()
    }

    pub fn run_command(command: &str, options: &ProcessOptions) -> Result<ProcessResult> {
        if trim(command).is_empty() {
            return Err(FastAtomsError::invalid_argument(
                "run_command: the command is empty",
            ));
        }

        let mut result = ProcessResult::default();
        let temporary_log = options.log_path.as_os_str().is_empty();
        result.log_path = if temporary_log {
            make_temporary_log_path()
        } else {
            options.log_path.clone()
        };

        if !options.working_directory.as_os_str().is_empty() {
            let _ = fs::create_dir_all(&options.working_directory);
            if !options.working_directory.is_dir() {
                return Err(FastAtomsError::runtime(format!(
                    "run_command: working directory '{}' does not exist",
                    options.working_directory.display()
                )));
            }
        }
        if let Some(parent) = result.log_path.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }

        let log_file = File::create(&result.log_path).map_err(|e| {
            FastAtomsError::runtime(format!(
                "run_command: cannot create log file '{}': {}",
                result.log_path.display(),
                e
            ))
        })?;
        let log_err = log_file.try_clone()?;

        #[cfg(unix)]
        let mut cmd = {
            use std::os::unix::process::CommandExt;
            let mut c = Command::new("/bin/sh");
            c.arg("-c").arg(command);
            // Put the shell and its descendants into their own process group
            // so a timeout kills the whole tree.
            unsafe {
                c.pre_exec(|| {
                    libc::setpgid(0, 0);
                    Ok(())
                });
            }
            c
        };
        #[cfg(not(unix))]
        let mut cmd = {
            let mut c = Command::new("cmd");
            c.arg("/C").arg(command);
            c
        };

        if !options.working_directory.as_os_str().is_empty() {
            cmd.current_dir(&options.working_directory);
        }
        let overrides: HashMap<&str, &str> = options
            .environment
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        for (k, v) in overrides {
            cmd.env(k, v);
        }
        cmd.stdout(Stdio::from(log_file));
        cmd.stderr(Stdio::from(log_err));

        let mut child = cmd.spawn().map_err(|e| {
            FastAtomsError::runtime(format!("run_command: spawn failed: {}", e))
        })?;

        let status = if options.timeout_seconds > 0.0 {
            let deadline = Instant::now() + Duration::from_secs_f64(options.timeout_seconds);
            loop {
                if let Some(st) = child.try_wait()? {
                    break st;
                }
                if Instant::now() >= deadline {
                    result.timed_out = true;
                    #[cfg(unix)]
                    unsafe {
                        let pgid = -(child.id() as libc::pid_t);
                        libc::kill(pgid, libc::SIGTERM);
                    }
                    #[cfg(not(unix))]
                    let _ = child.kill();

                    let grace = Instant::now() + Duration::from_secs(2);
                    let mut reaped = None;
                    while Instant::now() < grace {
                        if let Some(st) = child.try_wait()? {
                            reaped = Some(st);
                            break;
                        }
                        thread::sleep(Duration::from_millis(20));
                    }
                    if let Some(st) = reaped {
                        break st;
                    }
                    #[cfg(unix)]
                    unsafe {
                        let pgid = -(child.id() as libc::pid_t);
                        libc::kill(pgid, libc::SIGKILL);
                    }
                    #[cfg(not(unix))]
                    let _ = child.kill();
                    break child.wait()?;
                }
                thread::sleep(Duration::from_millis(20));
            }
        } else {
            child.wait()?
        };

        if let Some(code) = status.code() {
            result.exit_code = code;
        } else {
            #[cfg(unix)]
            {
                use std::os::unix::process::ExitStatusExt;
                if let Some(sig) = status.signal() {
                    result.signalled = true;
                    result.signal_number = sig;
                    result.exit_code = 128 + sig;
                }
            }
        }

        result.log_tail = read_tail(&result.log_path);
        if temporary_log {
            let _ = fs::remove_file(&result.log_path);
            result.log_path.clear();
        }
        Ok(result)
    }

    pub struct Subprocess {
        program: String,
        log_path: PathBuf,
        owns_log: bool,
        child: Child,
        stdin: Option<ChildStdin>,
        stdout: Option<ChildStdout>,
        running: bool,
        status: i32,
        reaped: bool,
    }

    impl Subprocess {
        pub fn new(program: String, args: &[String], options: &ProcessOptions) -> Result<Self> {
            let owns_log = options.log_path.as_os_str().is_empty();
            let log_path = if owns_log {
                make_temporary_log_path()
            } else {
                options.log_path.clone()
            };
            if let Some(parent) = log_path.parent() {
                if !parent.as_os_str().is_empty() {
                    let _ = fs::create_dir_all(parent);
                }
            }
            let log_file = File::create(&log_path).map_err(|e| {
                FastAtomsError::runtime(format!(
                    "{}: cannot open log file '{}': {}",
                    program,
                    log_path.display(),
                    e
                ))
            })?;

            let mut cmd = Command::new(&program);
            cmd.args(args)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::from(log_file));
            if !options.working_directory.as_os_str().is_empty() {
                cmd.current_dir(&options.working_directory);
            }
            for (k, v) in &options.environment {
                cmd.env(k, v);
            }

            let mut child = cmd.spawn().map_err(|e| {
                if owns_log {
                    let _ = fs::remove_file(&log_path);
                }
                FastAtomsError::runtime(format!("{}: failed to start worker: {}", program, e))
            })?;
            let stdin = child.stdin.take();
            let stdout = child.stdout.take();

            Ok(Self {
                program,
                log_path,
                owns_log,
                child,
                stdin,
                stdout,
                running: true,
                status: -1,
                reaped: false,
            })
        }

        pub fn running(&self) -> bool {
            self.running
        }

        pub fn pid(&self) -> u32 {
            self.child.id()
        }

        pub fn write_exact(&mut self, data: &[u8]) -> Result<()> {
            let Some(stdin) = self.stdin.as_mut() else {
                return Err(FastAtomsError::runtime(format!(
                    "{}: the input pipe is closed",
                    self.program
                )));
            };
            stdin.write_all(data).map_err(|e| {
                self.running = false;
                FastAtomsError::runtime(format!(
                    "{}: writing to the worker failed ({})",
                    self.program, e
                ))
            })
        }

        pub fn read_exact(&mut self, data: &mut [u8]) -> Result<()> {
            let Some(stdout) = self.stdout.as_mut() else {
                return Err(FastAtomsError::runtime(format!(
                    "{}: the output pipe is closed",
                    self.program
                )));
            };
            stdout.read_exact(data).map_err(|e| {
                self.running = false;
                if e.kind() == std::io::ErrorKind::UnexpectedEof {
                    FastAtomsError::runtime(format!(
                        "{}: the worker exited unexpectedly",
                        self.program
                    ))
                } else {
                    FastAtomsError::runtime(format!(
                        "{}: reading from the worker failed ({})",
                        self.program, e
                    ))
                }
            })
        }

        pub fn close_input(&mut self) {
            self.stdin.take();
        }

        pub fn wait(&mut self) -> i32 {
            if self.reaped {
                return self.status;
            }
            match self.child.wait() {
                Ok(st) => {
                    self.reaped = true;
                    self.running = false;
                    self.status = st.code().unwrap_or(-1);
                    self.status
                }
                Err(_) => -1,
            }
        }

        pub fn terminate(&mut self) {
            if self.reaped {
                return;
            }
            for _ in 0..20 {
                if let Ok(Some(st)) = self.child.try_wait() {
                    self.reaped = true;
                    self.running = false;
                    self.status = st.code().unwrap_or(-1);
                    return;
                }
                thread::sleep(Duration::from_millis(10));
            }
            #[cfg(unix)]
            unsafe {
                libc::kill(self.child.id() as libc::pid_t, libc::SIGTERM);
            }
            for _ in 0..50 {
                if let Ok(Some(st)) = self.child.try_wait() {
                    self.reaped = true;
                    self.running = false;
                    self.status = st.code().unwrap_or(-1);
                    return;
                }
                thread::sleep(Duration::from_millis(10));
            }
            let _ = self.child.kill();
            self.wait();
        }

        pub fn error_tail(&self, max_bytes: usize) -> String {
            let text = read_tail(&self.log_path);
            if text.len() > max_bytes {
                let start = text.floor_char_boundary(text.len() - max_bytes);
                text[start..].to_string()
            } else {
                text
            }
        }
    }

    impl Drop for Subprocess {
        fn drop(&mut self) {
            if self.running {
                self.close_input();
                self.terminate();
            }
            if self.owns_log && !self.log_path.as_os_str().is_empty() {
                let _ = fs::remove_file(&self.log_path);
            }
        }
    }
}

pub mod math {
    const SQRT_PI: f64 = 1.772453850905516027298167483341;

    fn erf_small_abs(z: f64) -> f64 {
        // Convergent all-positive series: erf(z) = (2/sqrt(pi)) * exp(-z^2) * z * sum (2 z^2)^n / (2n+1)!!
        let z2 = z * z;
        let two_z2 = 2.0 * z2;
        let mut sum = 1.0;
        let mut term = 1.0;
        for n in 1..100 {
            term *= two_z2 / ((2 * n + 1) as f64);
            sum += term;
            if term <= sum * 1e-16 {
                break;
            }
        }
        (2.0 / SQRT_PI) * (-z2).exp() * z * sum
    }

    fn erfc_cf_abs(z: f64) -> f64 {
        // Modified Lentz's method for erfc(z) = exp(-z^2)/sqrt(pi) * 1/(z + 0.5/(z + 1/(z + ...)))
        let tiny = 1e-300;
        let mut f = z;
        let mut c = f;
        let mut d = 0.0;
        for k in 1..120 {
            let a = (k as f64) * 0.5;
            d = z + a * d;
            if d.abs() < tiny {
                d = tiny;
            }
            c = z + a / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let delta = c * d;
            f *= delta;
            if (delta - 1.0).abs() < 1e-16 {
                break;
            }
        }
        (-z * z).exp() / (SQRT_PI * f)
    }

    /// Gauss error function erf(x) computed to IEEE 754 precision.
    pub fn erf(x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        let sign = if x < 0.0 { -1.0 } else { 1.0 };
        let z = x.abs();
        if z == 0.0 {
            return x;
        }
        if z > 6.0 {
            return sign;
        }
        if z < 2.2 {
            sign * erf_small_abs(z)
        } else {
            sign * (1.0 - erfc_cf_abs(z))
        }
    }

    /// Complementary error function erfc(x) = 1 - erf(x) computed to IEEE 754 precision.
    pub fn erfc(x: f64) -> f64 {
        if x.is_nan() {
            return f64::NAN;
        }
        if x < 0.0 {
            return 2.0 - erfc(-x);
        }
        if x == 0.0 {
            return 1.0;
        }
        if x > 27.5 {
            return 0.0;
        }
        if x < 2.2 {
            1.0 - erf_small_abs(x)
        } else {
            erfc_cf_abs(x)
        }
    }
}

pub use math::*;
pub use process::*;
pub use text::*;
