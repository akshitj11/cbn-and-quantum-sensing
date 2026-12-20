//! Draw the magnetometer figures from the sweep CSVs.
//!
//! Reads `results/mag_efficiency.csv`, `results/mag_shots.csv`,
//! `results/mag_misspec.csv`, and the least-squares row of
//! `results/magnetometer_sweep.csv`, then writes three SVGs to `docs/figures/`.
//! The SVG is written by hand, so the figures need no plotting dependency.
//!
//! Run from the repo root after the four `train_mag*` sweeps:
//! `cargo run -p clifford-nn --release --bin plot_mag_results`

use clifford_nn::mag_models::{CliffordMag, CliffordMagRaw, FlatMag, FlatMlpMag};
use clifford_nn::magnetometer::MagConfig;

// Okabe-Ito colours, distinguishable with the common forms of colour blindness.
const BLUE: &str = "#0072B2";
const VERMILLION: &str = "#D55E00";
const GREEN: &str = "#009E73";
const GREY: &str = "#7a7a7a";

const INK: &str = "#1f2328";
const MUTED: &str = "#59636e";
const GRID: &str = "#e6e9ed";
const AXIS: &str = "#8c959f";
const CARD: &str = "#ffffff";
const BORDER: &str = "#d1d9e0";

const WIDTH: f64 = 820.0;
const HEIGHT: f64 = 440.0;
const LEFT: f64 = 76.0;
const RIGHT: f64 = 250.0;
const TOP: f64 = 76.0;
const BOTTOM: f64 = 60.0;
const FONT: &str = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif";

/// Hidden width the magnetometer sweeps train with; must match the sweep binaries.
const HIDDEN: usize = 8;

fn main() -> Result<(), String> {
    let efficiency = Table::read("results/mag_efficiency.csv")?;
    let shots = Table::read("results/mag_shots.csv")?;
    let misspec = Table::read("results/mag_misspec.csv")?;
    let floor = noise_floor(&Table::read("results/magnetometer_sweep.csv")?);

    std::fs::create_dir_all("docs/figures").map_err(|e| format!("docs/figures: {e}"))?;
    for (name, chart) in [
        ("mag_efficiency.svg", efficiency_chart(&efficiency, floor)),
        ("mag_shots.svg", shots_chart(&shots)),
        ("mag_misspec.svg", misspec_chart(&misspec)),
    ] {
        let path = format!("docs/figures/{name}");
        std::fs::write(&path, chart.render()).map_err(|e| format!("{path}: {e}"))?;
        println!("wrote {path}");
    }
    Ok(())
}

// ----------------------------------------------------------------------------
// Figures
// ----------------------------------------------------------------------------

fn efficiency_chart(table: &Table, floor: f64) -> Chart {
    let clifford = mean_std_by_x(&table.points("model", "clifford_raw", "train_size", "field_mse"));
    let mlp = mean_std_by_x(&table.points("model", "flat_mlp", "train_size", "field_mse"));
    let b_max = f64::from(MagConfig::default().b_max);
    let zero_field = b_max * b_max / 2.0;

    let xs: Vec<f64> = clifford.iter().map(|g| g.0).collect();
    let mut ys: Vec<f64> = clifford
        .iter()
        .chain(&mlp)
        .flat_map(|g| [g.1 - g.2, g.1 + g.2])
        .collect();
    ys.extend([floor, zero_field]);
    let (x_lo, x_hi) = log_range(lowest(&xs), highest(&xs));
    let (y_lo, y_hi) = log_range(lowest(&ys), highest(&ys));

    let clifford_params = CliffordMagRaw::new(HIDDEN).num_params();
    let mlp_params = FlatMlpMag::new(FlatMlpMag::hidden_for_params(clifford_params)).num_params();
    Chart {
        title: format!(
            "Clifford is on the noise floor at {} labels; the MLP is not at {}",
            lowest(&xs),
            highest(&xs)
        ),
        subtitle: "Both nets get the raw readout and axis. Field MSE on 500 held-out samples, \
                   mean ± 1 sd over 5 seeds."
            .into(),
        x_label: "labeled training fields".into(),
        y_label: "field MSE".into(),
        x: Scale::Log(x_lo, x_hi),
        y: Scale::Log(y_lo, y_hi),
        x_ticks: log_ticks(x_lo, x_hi),
        y_ticks: log_ticks(y_lo, y_hi),
        series: vec![
            Series::new(
                format!("Clifford raw, {clifford_params} params"),
                BLUE,
                Marker::Circle,
                means(&clifford),
            )
            .with_err(sds(&clifford)),
            Series::new(
                format!("tanh MLP, {mlp_params} params"),
                VERMILLION,
                Marker::Square,
                means(&mlp),
            )
            .with_err(sds(&mlp)),
            Series::new(
                "least-squares floor",
                GREY,
                Marker::None,
                vec![(x_lo, floor), (x_hi, floor)],
            )
            .line(Line::Dashed),
            Series::new(
                "always predict zero",
                GREY,
                Marker::None,
                vec![(x_lo, zero_field), (x_hi, zero_field)],
            )
            .line(Line::Dotted),
        ],
    }
}

fn shots_chart(table: &Table) -> Chart {
    let rms = |model: &str| table.points("model", model, "n_shots", "rms_err");
    // The estimators agree to about three digits, so their markers sit a little
    // left and right of the true n with no connecting lines; otherwise one hides
    // another, and a shifted line on a falling curve would look lower.
    let nudge = |points: Vec<(f64, f64)>, factor: f64| -> Vec<(f64, f64)> {
        points.into_iter().map(|(x, y)| (x * factor, y)).collect()
    };
    let series = vec![
        Series::new("least squares", GREEN, Marker::Diamond, rms("classical")).line(Line::Hidden),
        Series::new(
            "Clifford",
            BLUE,
            Marker::Circle,
            nudge(rms("clifford"), 1.0 / 1.1),
        )
        .line(Line::Hidden),
        Series::new("flat", VERMILLION, Marker::Square, nudge(rms("flat"), 1.1)).line(Line::Hidden),
        Series::new(
            "√CRB, unbiased bound",
            GREY,
            Marker::None,
            table.points("model", "classical", "n_shots", "crb_rms"),
        )
        .line(Line::Dashed),
    ];
    let xs: Vec<f64> = series[0].points.iter().map(|p| p.0).collect();
    let ys: Vec<f64> = series
        .iter()
        .flat_map(|s| s.points.iter().map(|p| p.1))
        .collect();
    let (x_lo, x_hi) = log_range(lowest(&xs), highest(&xs));
    let (y_lo, y_hi) = log_range(lowest(&ys), highest(&ys));
    Chart {
        title: "RMS error falls as 1/√n and sits on the Cramér-Rao bound".into(),
        subtitle: "Binomial readout, n shots per axis, 500 held-out samples. Nets pool 3 seeds. \
                   Markers are spread around each n."
            .into(),
        x_label: "shots per axis, n".into(),
        y_label: "RMS field error".into(),
        x: Scale::Log(x_lo, x_hi),
        y: Scale::Log(y_lo, y_hi),
        x_ticks: xs.iter().map(|&x| (x, format!("{x}"))).collect(),
        y_ticks: log_ticks(y_lo, y_hi),
        series,
    }
}

fn misspec_chart(table: &Table) -> Chart {
    let mse = |model: &str| table.points("model", model, "defect", "field_mse");
    let clifford_params = CliffordMag::new(HIDDEN).num_params();
    let flat_params = FlatMag::new(FlatMag::hidden_for_params(clifford_params)).num_params();
    let series = vec![
        Series::new(
            "least squares, naive",
            GREY,
            Marker::Triangle,
            mse("classical_naive"),
        ),
        Series::new(
            "least squares, oracle",
            GREEN,
            Marker::Diamond,
            mse("classical_oracle"),
        ),
        Series::new(
            format!("Clifford, {clifford_params} params"),
            BLUE,
            Marker::Circle,
            mse("clifford"),
        ),
        Series::new(
            format!("flat, {flat_params} params"),
            VERMILLION,
            Marker::Square,
            mse("flat"),
        ),
    ];
    let worst = |s: &Series| s.points.last().map_or(f64::NAN, |p| p.1);
    let lag = worst(&series[2]) / worst(&series[3]);
    let ys: Vec<f64> = series
        .iter()
        .flat_map(|s| s.points.iter().map(|p| p.1))
        .collect();
    let (y_lo, y_hi) = log_range(lowest(&ys), highest(&ys));
    Chart {
        title: format!("The flat net tracks the oracle; Clifford lags {lag:.0}× at d = 1"),
        subtitle: "Hard-iron, soft-iron, and T2 errors all grow with d. Field MSE on 500 \
                   held-out samples, nets averaged over 3 seeds."
            .into(),
        x_label: "defect level d".into(),
        y_label: "field MSE".into(),
        x: Scale::Linear(-0.06, 1.06),
        y: Scale::Log(y_lo, y_hi),
        x_ticks: [0.0, 0.25, 0.5, 0.75, 1.0]
            .iter()
            .map(|&x| (x, format!("{x}")))
            .collect(),
        y_ticks: log_ticks(y_lo, y_hi),
        series,
    }
}

// ----------------------------------------------------------------------------
// CSV and statistics
// ----------------------------------------------------------------------------

struct Table {
    header: Vec<String>,
    rows: Vec<Vec<String>>,
}

impl Table {
    fn read(path: &str) -> Result<Self, String> {
        let text = std::fs::read_to_string(path).map_err(|e| {
            format!("{path}: {e}. Run the sweeps first, for example with scripts/reproduce.sh")
        })?;
        Self::parse(&text).ok_or_else(|| format!("{path}: no header row"))
    }

    fn parse(text: &str) -> Option<Self> {
        let split = |line: &str| line.split(',').map(|f| f.trim().to_string()).collect();
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let header = split(lines.next()?);
        let rows = lines.map(split).collect();
        Some(Self { header, rows })
    }

    fn col(&self, name: &str) -> usize {
        self.header
            .iter()
            .position(|h| h == name)
            .unwrap_or_else(|| panic!("no column named {name}"))
    }

    /// `(x, y)` pairs from the rows whose `key` column equals `value`.
    fn points(&self, key: &str, value: &str, x: &str, y: &str) -> Vec<(f64, f64)> {
        let (k, xi, yi) = (self.col(key), self.col(x), self.col(y));
        self.rows
            .iter()
            .filter(|row| row[k] == value)
            .map(|row| (num(&row[xi]), num(&row[yi])))
            .collect()
    }
}

fn num(field: &str) -> f64 {
    field
        .parse()
        .unwrap_or_else(|_| panic!("not a number: {field}"))
}

/// Field MSE of least squares on the default protocol.
fn noise_floor(sweep: &Table) -> f64 {
    sweep
        .points("model", "classical", "train_size", "field_mse")
        .first()
        .expect("magnetometer_sweep.csv has no classical row")
        .1
}

/// Mean and sample standard deviation.
fn mean_std(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    if xs.len() < 2 {
        return (mean, 0.0);
    }
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, var.sqrt())
}

/// Group points by x and reduce each group to `(x, mean, sd)`, sorted by x.
fn mean_std_by_x(points: &[(f64, f64)]) -> Vec<(f64, f64, f64)> {
    let mut xs: Vec<f64> = points.iter().map(|p| p.0).collect();
    xs.sort_by(f64::total_cmp);
    xs.dedup();
    xs.into_iter()
        .map(|x| {
            let ys: Vec<f64> = points.iter().filter(|p| p.0 == x).map(|p| p.1).collect();
            let (mean, sd) = mean_std(&ys);
            (x, mean, sd)
        })
        .collect()
}

fn means(groups: &[(f64, f64, f64)]) -> Vec<(f64, f64)> {
    groups.iter().map(|g| (g.0, g.1)).collect()
}

fn sds(groups: &[(f64, f64, f64)]) -> Vec<f64> {
    groups.iter().map(|g| g.2).collect()
}

fn lowest(xs: &[f64]) -> f64 {
    xs.iter().copied().fold(f64::INFINITY, f64::min)
}

fn highest(xs: &[f64]) -> f64 {
    xs.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

// ----------------------------------------------------------------------------
// Axes
// ----------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum Scale {
    Linear(f64, f64),
    Log(f64, f64),
}

impl Scale {
    /// Position of `v` along the axis: 0 at the low end, 1 at the high end.
    fn frac(self, v: f64) -> f64 {
        match self {
            Scale::Linear(lo, hi) => (v - lo) / (hi - lo),
            Scale::Log(lo, hi) => (v.ln() - lo.ln()) / (hi.ln() - lo.ln()),
        }
    }

    fn clamp(self, v: f64) -> f64 {
        match self {
            Scale::Linear(lo, hi) | Scale::Log(lo, hi) => v.clamp(lo, hi),
        }
    }
}

/// `m * 10^k`, rounded once, so tick values like 0.05 come out exact.
fn pow10(m: f64, k: i32) -> f64 {
    if k >= 0 {
        m * 10f64.powi(k)
    } else {
        m / 10f64.powi(-k)
    }
}

/// A log axis around `[min, max]` with a factor of 1.5 of padding, snapped
/// out to whole decades when it spans more than two of them.
fn log_range(min: f64, max: f64) -> (f64, f64) {
    let (lo, hi) = (min / 1.5, max * 1.5);
    if (hi / lo).log10() > 2.0 {
        (
            pow10(1.0, lo.log10().floor() as i32),
            pow10(1.0, hi.log10().ceil() as i32),
        )
    } else {
        (lo, hi)
    }
}

/// Labeled ticks for a log axis: whole decades when it spans more than two of
/// them, otherwise 1, 2, and 5 times each power of ten.
fn log_ticks(lo: f64, hi: f64) -> Vec<(f64, String)> {
    let mantissas: &[f64] = if (hi / lo).log10() > 2.001 {
        &[1.0]
    } else {
        &[1.0, 2.0, 5.0]
    };
    let mut ticks = Vec::new();
    for k in (lo.log10().floor() as i32)..=(hi.log10().ceil() as i32) {
        for &m in mantissas {
            let v = pow10(m, k);
            if v >= lo * (1.0 - 1e-9) && v <= hi * (1.0 + 1e-9) {
                ticks.push((v, fmt_tick(m, k)));
            }
        }
    }
    ticks
}

fn fmt_tick(m: f64, k: i32) -> String {
    let decimals = usize::try_from(-k).unwrap_or(0);
    format!("{:.*}", decimals, pow10(m, k))
}

// ----------------------------------------------------------------------------
// SVG
// ----------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Marker {
    None,
    Circle,
    Square,
    Diamond,
    Triangle,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Line {
    Solid,
    Dashed,
    Dotted,
    Hidden,
}

impl Line {
    fn attr(self) -> &'static str {
        match self {
            Line::Solid | Line::Hidden => "",
            Line::Dashed => r#" stroke-dasharray="7 5""#,
            Line::Dotted => r#" stroke-dasharray="2 4" stroke-linecap="round""#,
        }
    }
}

struct Series {
    label: String,
    color: &'static str,
    line: Line,
    marker: Marker,
    points: Vec<(f64, f64)>,
    /// Half-height of the error bar at each point; empty for none.
    err: Vec<f64>,
}

impl Series {
    fn new(
        label: impl Into<String>,
        color: &'static str,
        marker: Marker,
        points: Vec<(f64, f64)>,
    ) -> Self {
        Self {
            label: label.into(),
            color,
            line: Line::Solid,
            marker,
            points,
            err: Vec::new(),
        }
    }

    fn line(mut self, line: Line) -> Self {
        self.line = line;
        self
    }

    fn with_err(mut self, err: Vec<f64>) -> Self {
        self.err = err;
        self
    }
}

struct Chart {
    title: String,
    subtitle: String,
    x_label: String,
    y_label: String,
    x: Scale,
    y: Scale,
    x_ticks: Vec<(f64, String)>,
    y_ticks: Vec<(f64, String)>,
    series: Vec<Series>,
}

impl Chart {
    fn render(&self) -> String {
        let (pw, ph) = (WIDTH - LEFT - RIGHT, HEIGHT - TOP - BOTTOM);
        let px = |v: f64| LEFT + self.x.frac(v) * pw;
        let py = |v: f64| TOP + (1.0 - self.y.frac(v)) * ph;
        let mut out = vec![
            format!(
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}" font-family="{FONT}" role="img" aria-labelledby="title desc">"#
            ),
            format!(r#"<title id="title">{}</title>"#, esc(&self.title)),
            format!(r#"<desc id="desc">{}</desc>"#, esc(&self.subtitle)),
            format!(
                r#"<rect x="0.5" y="0.5" width="{}" height="{}" rx="10" fill="{CARD}" stroke="{BORDER}"/>"#,
                WIDTH - 1.0,
                HEIGHT - 1.0
            ),
            format!(
                r#"<text x="24" y="34" font-size="17" font-weight="600" fill="{INK}">{}</text>"#,
                esc(&self.title)
            ),
            format!(
                r#"<text x="24" y="55" font-size="12.5" fill="{MUTED}">{}</text>"#,
                esc(&self.subtitle)
            ),
        ];

        for (v, label) in &self.y_ticks {
            let y = py(*v);
            out.push(format!(
                r#"<line x1="{LEFT}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}" stroke="{GRID}"/>"#,
                LEFT + pw
            ));
            out.push(format!(
                r#"<text x="{:.1}" y="{:.1}" font-size="12" text-anchor="end" fill="{MUTED}">{}</text>"#,
                LEFT - 8.0,
                y + 4.0,
                esc(label)
            ));
        }
        for (v, label) in &self.x_ticks {
            let x = px(*v);
            out.push(format!(
                r#"<line x1="{x:.1}" y1="{TOP}" x2="{x:.1}" y2="{:.1}" stroke="{GRID}"/>"#,
                TOP + ph
            ));
            out.push(format!(
                r#"<text x="{x:.1}" y="{:.1}" font-size="12" text-anchor="middle" fill="{MUTED}">{}</text>"#,
                TOP + ph + 18.0,
                esc(label)
            ));
        }
        out.push(format!(
            r#"<path d="M{LEFT},{TOP} V{:.1} H{:.1}" fill="none" stroke="{AXIS}"/>"#,
            TOP + ph,
            LEFT + pw
        ));
        out.push(format!(
            r#"<text x="{:.1}" y="{:.1}" font-size="12.5" text-anchor="middle" fill="{INK}">{}</text>"#,
            LEFT + pw / 2.0,
            HEIGHT - 16.0,
            esc(&self.x_label)
        ));
        out.push(format!(
            r#"<text transform="translate(22 {:.1}) rotate(-90)" font-size="12.5" text-anchor="middle" fill="{INK}">{}</text>"#,
            TOP + ph / 2.0,
            esc(&self.y_label)
        ));

        out.push(format!(
            r#"<clipPath id="plot"><rect x="{LEFT}" y="{TOP}" width="{pw}" height="{ph}"/></clipPath>"#
        ));
        out.push(r#"<g clip-path="url(#plot)">"#.to_string());
        for s in &self.series {
            if s.line != Line::Hidden {
                let points: Vec<String> = s
                    .points
                    .iter()
                    .map(|&(x, y)| format!("{:.1},{:.1}", px(x), py(y)))
                    .collect();
                out.push(format!(
                    r#"<polyline points="{}" fill="none" stroke="{}" stroke-width="2.2" stroke-linejoin="round"{}/>"#,
                    points.join(" "),
                    s.color,
                    s.line.attr()
                ));
            }
            for (&(x, y), &e) in s.points.iter().zip(&s.err) {
                let (x, top, bottom) = (px(x), py(self.y.clamp(y + e)), py(self.y.clamp(y - e)));
                out.push(format!(
                    r#"<path d="M{x:.1},{top:.1} V{bottom:.1} M{:.1},{top:.1} H{:.1} M{:.1},{bottom:.1} H{:.1}" fill="none" stroke="{}" stroke-width="1.5"/>"#,
                    x - 4.0,
                    x + 4.0,
                    x - 4.0,
                    x + 4.0,
                    s.color
                ));
            }
        }
        for s in &self.series {
            for &(x, y) in &s.points {
                out.extend(marker(s.marker, px(x), py(y), s.color));
            }
        }
        out.push("</g>".to_string());

        let lx = LEFT + pw + 24.0;
        for (i, s) in self.series.iter().enumerate() {
            let y = TOP + 8.0 + 26.0 * i as f64;
            if s.line != Line::Hidden {
                out.push(format!(
                    r#"<line x1="{lx:.1}" y1="{y:.1}" x2="{:.1}" y2="{y:.1}" stroke="{}" stroke-width="2.2"{}/>"#,
                    lx + 28.0,
                    s.color,
                    s.line.attr()
                ));
            }
            out.extend(marker(s.marker, lx + 14.0, y, s.color));
            out.push(format!(
                r#"<text x="{:.1}" y="{:.1}" font-size="12.5" fill="{INK}">{}</text>"#,
                lx + 36.0,
                y + 4.5,
                esc(&s.label)
            ));
        }
        out.push("</svg>".to_string());
        out.join("\n") + "\n"
    }
}

/// A hollow marker centred on `(x, y)`, or nothing for `Marker::None`.
fn marker(kind: Marker, x: f64, y: f64, color: &str) -> Option<String> {
    let style = format!(r#"fill="{CARD}" stroke="{color}" stroke-width="2""#);
    match kind {
        Marker::None => None,
        Marker::Circle => Some(format!(
            r#"<circle cx="{x:.1}" cy="{y:.1}" r="4.5" {style}/>"#
        )),
        Marker::Square => Some(format!(
            r#"<rect x="{:.1}" y="{:.1}" width="8" height="8" {style}/>"#,
            x - 4.0,
            y - 4.0
        )),
        Marker::Diamond => Some(format!(
            r#"<path d="M{x:.1},{:.1} L{:.1},{y:.1} L{x:.1},{:.1} L{:.1},{y:.1} Z" {style}/>"#,
            y - 5.5,
            x + 5.5,
            y + 5.5,
            x - 5.5
        )),
        Marker::Triangle => Some(format!(
            r#"<path d="M{x:.1},{:.1} L{:.1},{:.1} L{:.1},{:.1} Z" {style}/>"#,
            y - 5.5,
            x + 5.0,
            y + 4.0,
            x - 5.0,
            y + 4.0
        )),
    }
}

fn esc(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() <= 1e-9 * b.abs().max(1.0)
    }

    fn labels(ticks: &[(f64, String)]) -> Vec<&str> {
        ticks.iter().map(|t| t.1.as_str()).collect()
    }

    #[test]
    fn wide_log_axes_tick_at_decades() {
        assert_eq!(
            labels(&log_ticks(0.001, 1.0)),
            ["0.001", "0.01", "0.1", "1"]
        );
    }

    #[test]
    fn narrow_log_axes_tick_at_1_2_5() {
        assert_eq!(labels(&log_ticks(0.03, 0.29)), ["0.05", "0.1", "0.2"]);
        assert_eq!(
            labels(&log_ticks(13.0, 750.0)),
            ["20", "50", "100", "200", "500"]
        );
    }

    #[test]
    fn log_range_snaps_to_decades_only_when_wide() {
        let (lo, hi) = log_range(0.0019, 0.49);
        assert!(close(lo, 0.001) && close(hi, 1.0), "{lo} {hi}");
        let (lo, hi) = log_range(32.0, 512.0);
        assert!(close(lo, 32.0 / 1.5) && close(hi, 768.0), "{lo} {hi}");
    }

    #[test]
    fn mean_std_uses_the_sample_deviation() {
        let (mean, sd) = mean_std(&[1.0, 2.0, 3.0, 4.0]);
        assert!(close(mean, 2.5));
        assert!((sd - 1.290_994_4).abs() < 1e-6, "{sd}");
    }

    #[test]
    fn table_rows_group_by_x() {
        let table = Table::parse("model,n,v\na,1,2\nb,1,9\na,1,4\na,2,6\n").unwrap();
        let groups = mean_std_by_x(&table.points("model", "a", "n", "v"));
        assert_eq!(groups.len(), 2);
        assert!(close(groups[0].0, 1.0) && close(groups[0].1, 3.0));
        assert!(close(groups[1].0, 2.0) && close(groups[1].1, 6.0) && close(groups[1].2, 0.0));
    }

    #[test]
    fn render_draws_every_series_and_escapes_text() {
        let chart = Chart {
            title: "a < b & c".into(),
            subtitle: String::new(),
            x_label: "x".into(),
            y_label: "y".into(),
            x: Scale::Linear(0.0, 1.0),
            y: Scale::Log(0.01, 1.0),
            x_ticks: vec![(0.0, "0".into()), (1.0, "1".into())],
            y_ticks: log_ticks(0.01, 1.0),
            series: vec![
                Series::new("first", BLUE, Marker::Circle, vec![(0.2, 0.1), (0.8, 0.5)])
                    .with_err(vec![0.05, 0.1]),
                Series::new("second", GREY, Marker::None, vec![(0.0, 0.02), (1.0, 0.02)])
                    .line(Line::Dashed),
                Series::new("third", GREEN, Marker::Square, vec![(0.5, 0.3)]).line(Line::Hidden),
            ],
        };
        let svg = chart.render();
        assert!(svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>"));
        for label in ["first", "second", "third"] {
            assert!(svg.contains(&format!(">{label}</text>")), "{label}");
        }
        assert!(svg.contains("a &lt; b &amp; c") && !svg.contains("a < b"));
        // Two data points and one legend entry.
        assert_eq!(svg.matches("<circle").count(), 3);
        assert_eq!(svg.matches("stroke-dasharray").count(), 2);
        assert_eq!(svg.matches("<polyline").count(), 2);
    }
}
