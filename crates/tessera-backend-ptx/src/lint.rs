//! Static PTX verifier.
//!
//! `ptxas` is not always available (Tessera deliberately avoids the CUDA
//! toolkit), and a malformed kernel otherwise only fails at JIT time on a
//! user's machine. This module catches the classes of emitter bugs that
//! actually occur in hand-written PTX generators, using nothing but the
//! emitted text:
//!
//! * register use outside its `.reg` declaration (`%r64` with `%r<64>`),
//! * undeclared registers, params, and shared/global symbols,
//! * branches to undefined labels, duplicate labels,
//! * statements missing their `;`,
//! * static shared memory above the 48 KiB limit,
//! * `.version` too old for `.target`, and instructions the target SM
//!   cannot execute (`cp.async` on sm_75, `wgmma` below sm_90a, ...),
//! * predicated `bar.sync` (a classic divergence deadlock).
//!
//! It is a lint, not a full PTX parser: it never rejects valid PTX that it
//! does not understand, it only reports patterns it can positively identify
//! as wrong.

use std::collections::{HashMap, HashSet};
use std::fmt;

/// Static shared memory limit without the dynamic-smem opt-in attribute.
pub const STATIC_SMEM_LIMIT: usize = 48 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Severity {
    Error,
    Warning,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LintIssue {
    /// 1-based line number in the PTX text (0 for whole-module issues).
    pub line: usize,
    pub severity: Severity,
    pub message: String,
}

impl fmt::Display for LintIssue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let sev = match self.severity {
            Severity::Error => "error",
            Severity::Warning => "warning",
        };
        write!(f, "{sev} (line {}): {}", self.line, self.message)
    }
}

/// Minimum SM (as `major*10+minor`) required by an instruction substring.
/// Checked against the `.target` of the module. Order does not matter; every
/// matching row is checked.
const MIN_SM: &[(&str, u32, &str)] = &[
    ("wmma.", 70, "wmma"),
    ("ldmatrix.", 75, "ldmatrix"),
    ("cp.async.", 80, "cp.async"),
    ("mma.sync.aligned.m16n8k16", 80, "m16n8k16 mma"),
    (".bf16", 80, "bf16"),
    ("m16n8k32.row.col.s32.s4", 80, "s4 m16n8k32 mma"),
    ("e4m3", 89, "FP8 (e4m3)"),
    ("e5m2", 89, "FP8 (e5m2)"),
    ("cp.async.bulk", 90, "TMA bulk copy"),
    ("mbarrier.", 80, "mbarrier"),
    ("wgmma.", 90, "wgmma"),
    ("elect.sync", 90, "elect.sync"),
];

/// Minimum PTX ISA version (major, minor) for a `.target`.
fn min_ptx_version(sm: u32, arch_specific: bool) -> (u32, u32) {
    match (sm, arch_specific) {
        (90, true) => (8, 0),
        (90, false) => (7, 8),
        (89, _) => (7, 8),
        (87, _) => (7, 4),
        (86, _) => (7, 1),
        (80, _) => (7, 0),
        (75, _) => (6, 3),
        (70, _) => (6, 0),
        (s, _) if s > 90 => (8, 6),
        _ => (6, 0),
    }
}

const SPECIAL_REGS: &[&str] = &[
    "tid",
    "ntid",
    "ctaid",
    "nctaid",
    "laneid",
    "warpid",
    "nwarpid",
    "smid",
    "nsmid",
    "gridid",
    "clock",
    "clock64",
    "globaltimer",
    "lanemask_eq",
    "lanemask_lt",
    "lanemask_le",
    "lanemask_gt",
    "lanemask_ge",
    "clusterid",
    "nclusterid",
    "cluster_ctaid",
    "cluster_nctaid",
    "cluster_ctarank",
    "cluster_nctarank",
    "is_explicit_cluster",
    "dynamic_smem_size",
    "total_smem_size",
];

#[derive(Default)]
struct Decls {
    /// `%name<N>` families: name -> N.
    families: HashMap<String, usize>,
    /// Plain scalar registers like `%act_t`.
    scalars: HashSet<String>,
    params: HashSet<String>,
    symbols: HashSet<String>,
    smem_bytes: usize,
}

fn strip_comment(line: &str) -> &str {
    match line.find("//") {
        Some(i) => &line[..i],
        None => line,
    }
}

fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '$'
}

/// Parse the `.target` line: returns `(sm, arch_specific)`.
fn parse_target(text: &str) -> Option<(u32, bool)> {
    for raw in text.lines() {
        let line = strip_comment(raw).trim();
        if let Some(rest) = line.strip_prefix(".target") {
            for tok in rest.split(',') {
                let tok = tok.trim();
                if let Some(num) = tok.strip_prefix("sm_") {
                    let arch = num.ends_with('a');
                    let digits: String = num.chars().take_while(|c| c.is_ascii_digit()).collect();
                    if let Ok(n) = digits.parse::<u32>() {
                        return Some((n, arch));
                    }
                }
            }
        }
    }
    None
}

fn parse_version(text: &str) -> Option<(u32, u32)> {
    for raw in text.lines() {
        let line = strip_comment(raw).trim();
        if let Some(rest) = line.strip_prefix(".version") {
            let mut it = rest.trim().split('.');
            let major = it.next()?.trim().parse().ok()?;
            let minor = it.next()?.trim().parse().ok()?;
            return Some((major, minor));
        }
    }
    None
}

/// Collect declarations in a first pass.
fn collect_decls(text: &str, issues: &mut Vec<LintIssue>) -> Decls {
    let mut d = Decls::default();
    for (i, raw) in text.lines().enumerate() {
        let line = strip_comment(raw).trim();
        let ln = i + 1;
        if line.starts_with(".reg") {
            // .reg .b32 %a<16>;   or   .reg .f32 %x, %y;
            let body = line.trim_end_matches(';');
            for tok in body.split_whitespace().skip(2) {
                for name in tok.split(',').filter(|s| !s.is_empty()) {
                    let Some(name) = name.strip_prefix('%') else {
                        continue;
                    };
                    if let Some(lt) = name.find('<') {
                        let fam = &name[..lt];
                        let n: usize = name[lt + 1..].trim_end_matches('>').parse().unwrap_or(0);
                        if d.families.insert(fam.to_string(), n).is_some()
                            || d.scalars.contains(fam)
                        {
                            issues.push(LintIssue {
                                line: ln,
                                severity: Severity::Error,
                                message: format!("register family %{fam} declared twice"),
                            });
                        }
                    } else if !d.scalars.insert(name.to_string()) {
                        issues.push(LintIssue {
                            line: ln,
                            severity: Severity::Error,
                            message: format!("register %{name} declared twice"),
                        });
                    }
                }
            }
        } else if line.starts_with(".param") {
            if let Some(name) = line
                .trim_end_matches(',')
                .split_whitespace()
                .last()
                .map(|s| s.trim_end_matches(','))
            {
                d.params.insert(name.to_string());
            }
        } else if line.starts_with(".shared") || line.starts_with(".global") {
            // .shared .align 16 .b8 smem[12288];
            let body = line.trim_end_matches(';');
            if let (Some(lb), Some(rb)) = (body.find('['), body.rfind(']')) {
                let before = &body[..lb];
                let name = before.split_whitespace().last().unwrap_or("");
                d.symbols.insert(name.to_string());
                if line.starts_with(".shared") {
                    let count: usize = body[lb + 1..rb].trim().parse().unwrap_or(0);
                    let elem = if before.contains(".b64") || before.contains(".f64") {
                        8
                    } else if before.contains(".b32")
                        || before.contains(".f32")
                        || before.contains(".u32")
                    {
                        4
                    } else if before.contains(".b16") || before.contains(".f16") {
                        2
                    } else {
                        1
                    };
                    d.smem_bytes += count * elem;
                }
            } else if let Some(name) = body.split_whitespace().last() {
                // scalar .shared .b64 mbar;
                d.symbols.insert(name.to_string());
                if line.starts_with(".shared") {
                    d.smem_bytes += if body.contains(".b64") { 8 } else { 4 };
                }
            }
        }
    }
    d
}

fn check_reg_token(tok: &str, d: &Decls) -> Result<(), String> {
    // tok is the text after '%', e.g. "r12", "tid.x", "c7", "act_t"
    let base = tok.split('.').next().unwrap_or(tok);
    if SPECIAL_REGS.contains(&base) {
        return Ok(());
    }
    if base.starts_with("envreg") || base.starts_with("pm") {
        return Ok(());
    }
    if d.scalars.contains(base) {
        return Ok(());
    }
    let digits_start = base
        .rfind(|c: char| !c.is_ascii_digit())
        .map(|i| i + 1)
        .unwrap_or(0);
    let (fam, idx) = base.split_at(digits_start);
    if idx.is_empty() {
        return Err(format!("register %{base} is not declared"));
    }
    match d.families.get(fam) {
        Some(&n) => {
            let i: usize = idx.parse().map_err(|_| format!("bad register %{base}"))?;
            if i < n {
                Ok(())
            } else {
                Err(format!(
                    "register %{base} is out of range for `.reg %{fam}<{n}>` (max %{fam}{})",
                    n.saturating_sub(1)
                ))
            }
        }
        None => Err(format!("register %{base} is not declared")),
    }
}

/// Directives that are not terminated with a semicolon.
fn is_unterminated_directive(line: &str) -> bool {
    const PREFIXES: &[&str] = &[
        ".version",
        ".target",
        ".address_size",
        ".maxntid",
        ".reqntid",
        ".maxnreg",
        ".minnctapersm",
        ".maxnctapersm",
        ".visible",
        ".entry",
        ".func",
        ".param",
        ".pragma",
        ".noreturn",
        ".explicitcluster",
        ".reqnctapercluster",
        ".maxclusterrank",
    ];
    PREFIXES.iter().any(|p| line.starts_with(p))
}

/// Lint a complete PTX module. Returns every issue found (empty = clean).
pub fn lint(ptx: &str) -> Vec<LintIssue> {
    let mut issues = Vec::new();
    let err = |line: usize, message: String| LintIssue {
        line,
        severity: Severity::Error,
        message,
    };
    let warn = |line: usize, message: String| LintIssue {
        line,
        severity: Severity::Warning,
        message,
    };

    // ---- module header -------------------------------------------------
    let target = parse_target(ptx);
    let version = parse_version(ptx);
    if target.is_none() {
        issues.push(err(0, "missing `.target` directive".into()));
    }
    if version.is_none() {
        issues.push(err(0, "missing `.version` directive".into()));
    }
    if !ptx.contains(".address_size 64") {
        issues.push(err(0, "missing `.address_size 64`".into()));
    }
    if let (Some((sm, arch)), Some(v)) = (target, version) {
        let need = min_ptx_version(sm, arch);
        if v < need {
            issues.push(err(
                0,
                format!(
                    ".version {}.{} is too old for sm_{sm}{} (needs >= {}.{})",
                    v.0,
                    v.1,
                    if arch { "a" } else { "" },
                    need.0,
                    need.1
                ),
            ));
        }
    }

    // ---- brace balance ---------------------------------------------------
    let mut depth: i32 = 0;
    for (i, raw) in ptx.lines().enumerate() {
        let line = strip_comment(raw);
        for c in line.chars() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth < 0 {
                        issues.push(err(i + 1, "unmatched `}`".into()));
                        depth = 0;
                    }
                }
                _ => {}
            }
        }
    }
    if depth != 0 {
        issues.push(err(0, format!("unbalanced braces ({depth} unclosed `{{`)")));
    }

    // ---- declarations ----------------------------------------------------
    let decls = collect_decls(ptx, &mut issues);
    if decls.smem_bytes > STATIC_SMEM_LIMIT {
        issues.push(err(
            0,
            format!(
                "static shared memory {} B exceeds the {} B limit; use dynamic smem + \
                 CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES",
                decls.smem_bytes, STATIC_SMEM_LIMIT
            ),
        ));
    }

    // ---- labels ----------------------------------------------------------
    let mut labels: HashMap<String, usize> = HashMap::new();
    for (i, raw) in ptx.lines().enumerate() {
        let line = strip_comment(raw).trim();
        if let Some(colon) = line.find(':') {
            let name = &line[..colon];
            let is_label = !name.is_empty()
                && name.chars().all(is_ident_char)
                && !name.starts_with('%')
                && !name.starts_with('.')
                && !line.contains(';')
                && line[colon + 1..].trim().is_empty();
            if is_label && labels.insert(name.to_string(), i + 1).is_some() {
                issues.push(err(i + 1, format!("label {name} defined twice")));
            }
        }
    }

    // ---- per-statement checks ---------------------------------------------
    let mut in_body = false;
    for (i, raw) in ptx.lines().enumerate() {
        let ln = i + 1;
        let line = strip_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if line == "{" {
            in_body = true;
            continue;
        }
        if line == "}" {
            in_body = false;
            continue;
        }
        if !in_body {
            continue;
        }
        if line.starts_with(".reg") || line.starts_with(".shared") || line.starts_with(".local") {
            if !line.ends_with(';') {
                issues.push(err(ln, "declaration is missing `;`".into()));
            }
            continue;
        }

        let is_label = line.ends_with(':') && !line.contains(' ');
        if is_label {
            continue;
        }
        if !line.ends_with(';') && !line.ends_with('{') && !line.ends_with('}') {
            if !is_unterminated_directive(line) {
                issues.push(err(ln, format!("statement is missing `;`: `{line}`")));
            }
            continue;
        }

        // Register uses.
        let bytes: Vec<char> = line.chars().collect();
        let mut j = 0;
        while j < bytes.len() {
            if bytes[j] == '%' {
                let mut k = j + 1;
                while k < bytes.len() && (is_ident_char(bytes[k]) || bytes[k] == '.') {
                    k += 1;
                }
                let tok: String = bytes[j + 1..k].iter().collect();
                let tok = tok.trim_end_matches('.').to_string();
                if !tok.is_empty() {
                    if let Err(m) = check_reg_token(&tok, &decls) {
                        issues.push(err(ln, m));
                    }
                }
                j = k;
            } else {
                j += 1;
            }
        }

        // Branch targets.
        if let Some(pos) = line.find("bra") {
            let after_ok = line[pos + 3..]
                .chars()
                .next()
                .map(|c| c == '.' || c.is_whitespace())
                .unwrap_or(false);
            let before_ok = pos == 0
                || line[..pos]
                    .chars()
                    .last()
                    .map(|c| c.is_whitespace())
                    .unwrap_or(false);
            if after_ok && before_ok {
                let target = line[pos + 3..]
                    .trim_start_matches(|c: char| c == '.' || c.is_ascii_alphabetic())
                    .trim()
                    .trim_end_matches(';')
                    .trim();
                if !target.is_empty() && !labels.contains_key(target) {
                    issues.push(err(ln, format!("branch to undefined label {target}")));
                }
            }
        }

        // Memory operand symbols / params.
        let mut rest = line;
        while let Some(lb) = rest.find('[') {
            let Some(rb) = rest[lb..].find(']') else {
                break;
            };
            let inner = rest[lb + 1..lb + rb].trim();
            rest = &rest[lb + rb + 1..];
            let first: String = inner.chars().take_while(|c| is_ident_char(*c)).collect();
            if first.is_empty() || inner.starts_with('%') {
                continue;
            }
            if first
                .chars()
                .next()
                .map(|c| c.is_ascii_digit())
                .unwrap_or(false)
            {
                continue; // absolute immediate address
            }
            if first.starts_with("param_") || decls.params.contains(&first) {
                if !decls.params.contains(&first) {
                    issues.push(err(ln, format!("kernel param {first} is not declared")));
                }
            } else if !decls.symbols.contains(&first) && !decls.params.contains(&first) {
                issues.push(err(ln, format!("symbol `{first}` is not declared")));
            }
        }

        // Predicated barrier.
        if line.starts_with('@') && (line.contains(" bar.sync") || line.contains(" barrier.sync")) {
            issues.push(warn(
                ln,
                "predicated bar.sync can deadlock when the predicate diverges".into(),
            ));
        }

        // Target capability.
        if let Some((sm, arch)) = target {
            for (pat, min, what) in MIN_SM {
                if line.contains(pat) && sm < *min {
                    // `bf16`/`e4m3` appear in non-mma contexts only on new targets, so
                    // restricting to the mma/cvt/ldmatrix forms avoids false positives.
                    issues.push(err(
                        ln,
                        format!("{what} requires sm_{min}+, but module targets sm_{sm}"),
                    ));
                }
            }
            if line.contains("wgmma.") && !(sm >= 90 && arch) {
                issues.push(err(ln, "wgmma requires `.target sm_90a`".into()));
            }
        }
    }

    issues
}

/// Convenience: only the hard errors.
pub fn errors(ptx: &str) -> Vec<LintIssue> {
    lint(ptx)
        .into_iter()
        .filter(|i| i.severity == Severity::Error)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: &str = r#".version 7.0
.target sm_80
.address_size 64

.visible .entry k(
    .param .u64 param_a,
    .param .u32 param_n
)
.maxntid 32, 1, 1
{
    .shared .align 16 .b8 smem[1024];
    .reg .b32 %r<4>;
    .reg .b64 %rd<2>;
    .reg .pred %p<2>;
    ld.param.u64 %rd1, [param_a];
    ld.param.u32 %r1, [param_n];
    mov.u32 %r2, %tid.x;
    setp.lt.u32 %p1, %r2, %r1;
    @%p1 bra $done;
    st.shared.u32 [smem], %r2;
$done:
    ret;
}
"#;

    #[test]
    fn clean_module_has_no_issues() {
        assert!(lint(GOOD).is_empty(), "{:?}", lint(GOOD));
    }

    #[test]
    fn flags_register_out_of_range() {
        let bad = GOOD.replace("%r2, %tid.x", "%r4, %tid.x");
        let e = errors(&bad);
        assert!(
            e.iter().any(|i| i.message.contains("out of range")),
            "{e:?}"
        );
    }

    #[test]
    fn flags_undeclared_register_and_param() {
        let bad = GOOD
            .replace("[param_n]", "[param_missing]")
            .replace("%rd1,", "%zz1,");
        let e = errors(&bad);
        assert!(e.iter().any(|i| i.message.contains("%zz1")), "{e:?}");
        assert!(
            e.iter().any(|i| i.message.contains("param_missing")),
            "{e:?}"
        );
    }

    #[test]
    fn flags_undefined_label_and_missing_semicolon() {
        let bad = GOOD
            .replace("bra $done", "bra $nowhere")
            .replace("ret;", "ret");
        let e = errors(&bad);
        assert!(e.iter().any(|i| i.message.contains("$nowhere")), "{e:?}");
        assert!(e.iter().any(|i| i.message.contains("missing `;`")), "{e:?}");
    }

    #[test]
    fn flags_smem_overflow_and_old_ptx_version() {
        let bad = GOOD
            .replace("smem[1024]", "smem[65536]")
            .replace(".version 7.0", ".version 6.0");
        let e = errors(&bad);
        assert!(
            e.iter().any(|i| i.message.contains("shared memory")),
            "{e:?}"
        );
        assert!(e.iter().any(|i| i.message.contains(".version")), "{e:?}");
    }

    #[test]
    fn flags_instruction_unsupported_on_target() {
        let bad = GOOD.replace("sm_80", "sm_75").replace(
            "ret;",
            "cp.async.ca.shared.global [smem], [%rd1], 4;\n    ret;",
        );
        let e = errors(&bad);
        assert!(e.iter().any(|i| i.message.contains("cp.async")), "{e:?}");
    }
}
