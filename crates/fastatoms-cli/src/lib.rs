pub fn cli_version() -> &'static str {
    fastatoms_core::version()
}

/// Format a floating-point number in C printf scientific notation (e.g. `0.000e+00`, `-7.506e-03`).
pub fn format_sci(value: f64, prec: usize) -> String {
    if !value.is_finite() {
        return format!("{}", value);
    }
    let raw = format!("{:.*}", prec, value);
    let _ = raw;
    let sci = match prec {
        0 => format!("{:.0e}", value),
        1 => format!("{:.1e}", value),
        2 => format!("{:.2e}", value),
        3 => format!("{:.3e}", value),
        4 => format!("{:.4e}", value),
        6 => format!("{:.6e}", value),
        _ => format!("{:.*}e", prec, value),
    };
    if let Some((mantissa, exp)) = sci.split_once('e') {
        let exp_val: i32 = exp.parse().unwrap_or(0);
        if exp_val >= 0 {
            format!("{}e+{:02}", mantissa, exp_val)
        } else {
            format!("{}e-{:02}", mantissa, -exp_val)
        }
    } else {
        sci
    }
}
