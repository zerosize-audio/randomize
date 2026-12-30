// SPDX-FileCopyrightText: 2026 Zerosize Audio
// SPDX-License-Identifier: MIT OR Apache-2.0

//! What typed values need beyond `zerosize_ui::entry`.

fn norm_label(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_uppercase()
}

fn strip_unit(s: &str) -> &str {
    let t = s.trim();
    if let Some(x) = t.strip_suffix('%') {
        x.trim()
    } else if t.len() >= 2 && t[t.len() - 2..].eq_ignore_ascii_case("DB") {
        t[..t.len() - 2].trim()
    } else {
        t
    }
}

fn name_part(l: &str) -> &str {
    let end = l.find(|c: char| !c.is_ascii_digit()).unwrap_or(0);
    if end > 0 && end < l.len() && l.as_bytes()[end] == b' ' {
        l[end..].trim_start()
    } else {
        l
    }
}

/// General label-inverting parser extending `zerosize_ui::entry::read`:
/// strips `%` and `dB`, matches full labels or the name after a leading numeric index
/// (e.g. `"10 REVERSE"`), matches nearest number (`whole`, `tail`, or `lead` → auto-clamp),
/// and matches unique prefixes (ambiguous prefixes return `None`).
#[must_use]
pub fn read_with_units(
    text: &str,
    lo: i32,
    hi: i32,
    format: &dyn Fn(i32) -> String,
) -> Option<i32> {
    let typed = norm_label(strip_unit(text));
    if typed.is_empty() {
        return None;
    }
    let labels: Vec<(i32, String)> = (lo..=hi)
        .map(|v| (v, norm_label(strip_unit(&format(v)))))
        .collect();
    if let Some((v, _)) = labels
        .iter()
        .find(|(_, l)| *l == typed || name_part(l) == typed)
    {
        return Some(*v);
    }
    if let Ok(x) = typed.replace([' ', '+'], "").parse::<f64>()
        && x.is_finite()
    {
        let n = x.round();
        let whole = |l: &str| l.trim_start_matches('+').parse::<i32>().ok();
        let tail = |l: &str| {
            let start = l
                .rfind(|c: char| !c.is_ascii_digit() && c != '-')
                .map_or(0, |i| i + 1);
            if start < l.len() {
                l[start..].parse::<i32>().ok()
            } else {
                None
            }
        };
        let lead = |l: &str| {
            let end = l.find(|c: char| !c.is_ascii_digit()).unwrap_or(l.len());
            if end > 0 && end < l.len() && l.as_bytes()[end] == b' ' {
                l[..end].parse::<i32>().ok()
            } else {
                None
            }
        };
        for read in [whole, lead, tail] {
            let nearest = labels
                .iter()
                .filter_map(|(v, l)| read(l).map(|k| (*v, f64::from(k))))
                .min_by(|a, b| (a.1 - n).abs().total_cmp(&(b.1 - n).abs()));
            if let Some((v, _)) = nearest {
                return Some(v);
            }
        }
        return None;
    }
    let mut starts = labels
        .iter()
        .filter(|(_, l)| l.starts_with(&typed) || name_part(l).starts_with(&typed));
    match (starts.next(), starts.next()) {
        (Some((v, _)), None) => Some(*v),
        _ => None,
    }
}

/// For press-to-set controls (sliders, EQ/step bars): remembers the value from before the first
/// press of a double-click (within 0.3 s) so the double-click frame can restore it before calling
/// `zerosize_ui::entry::open(...)`.
#[must_use]
pub fn before_press(ui: &egui::Ui, resp: &egui::Response, v: i32) -> Option<i32> {
    let id = resp.id.with("zs-before-press");
    let (pressed, now) = ui.input(|i| (i.pointer.primary_pressed(), i.time));
    if pressed && resp.hovered() {
        let last = ui.memory(|m| m.data.get_temp::<(i32, f64)>(id));
        if last.is_none_or(|(_, t)| now - t > 0.3) {
            ui.memory_mut(|m| m.data.insert_temp(id, (v, now)));
        }
    }
    if resp.double_clicked() {
        ui.memory(|m| m.data.get_temp::<(i32, f64)>(id))
            .map(|(v, _)| v)
    } else {
        None
    }
}
