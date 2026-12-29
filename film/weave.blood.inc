/// Two pixels. A 32-second Bloodshot film, 960 x 540 points at 2x.
namespace bloodshot.weave

priv const BLACK: ui.Color = ui.Color.srgb(15u8, 15u8, 19u8, 1.0)
priv const WHITE: ui.Color = ui.Color.srgb(252u8, 248u8, 236u8, 1.0)
priv const RED: ui.Color = ui.Color.srgb(255u8, 73u8, 59u8, 1.0)
priv const MINT: ui.Color = ui.Color.srgb(107u8, 244u8, 196u8, 1.0)
priv const AMBER: ui.Color = ui.Color.srgb(255u8, 191u8, 81u8, 1.0)
priv const BLUE: ui.Color = ui.Color.srgb(142u8, 165u8, 255u8, 1.0)
priv const GRAY: ui.Color = ui.Color.srgb(171u8, 172u8, 186u8, 1.0)
priv const PANEL: ui.Color = ui.Color.srgb(37u8, 37u8, 44u8, 1.0)

priv fn enter(t: u64, at: u64, span: u64) -> f32 {
    bloodshot.snap_window(t, bloodshot.ms(at), bloodshot.ms(span))
}

priv fn shift(t: u64, at: u64, span: u64) -> f32 {
    bloodshot.curve_window(t, bloodshot.ms(at), bloodshot.ms(span), .CubicInOut)
}

priv fn fade(t: u64, at: u64, span: u64) -> f32 {
    bloodshot.ramp(t, bloodshot.ms(at), bloodshot.ms(span))
}

priv fn tile(mut v: ui.View<bloodshot.PreviewMsg>, key: str, x: f32, y: f32, w: f32, h: f32, r: f32, c: ui.Color) {
    if w < 0.1 || h < 0.1 || c.a < 0.005 { return }
    let _ = bloodshot.draw_panel_spec(mut v, key, ui.Rect.new(x, y, w, h), bloodshot.PanelSpec { radius: r, fill: c })
}

priv fn words(mut v: ui.View<bloodshot.PreviewMsg>, mut st: bloodshot.Stage, key: str, text: str,
    x: f32, y: f32, size: f32, color: ui.Color, face: u8, center: bool) {
    if color.a < 0.005 || text.len == 0 { return }
    let style = bloodshot.TypeStyle.new(size, face, color)
    let left = if center { x - style.width(text) * 0.5 } else { x }
    st.type_line(mut v, key, text, left, y, style)
}

priv fn title(mut v: ui.View<bloodshot.PreviewMsg>, mut st: bloodshot.Stage, key: str, text: str,
    x: f32, y: f32, size: f32, color: ui.Color) {
    words(mut v, mut st, key, text, x, y, size, color, ui.FACE_BOLD, true)
}

priv fn strokes(mut v: ui.View<bloodshot.PreviewMsg>, sk: bloodshot.Sketch) {
    let g = bloodshot.place(mut v, "lines", 0.0, 0.0, 960.0, 540.0)
    v.canvas("paths", ui.Size { w: 960.0, h: 540.0 }, { mut c, _ => let _ = bloodshot.paint_sketch(sk, mut c) })
    v.end(move g)
}

priv fn pen(w: f32, c: ui.Color) -> ui.canvas.StrokeStyle {
    ui.canvas.StrokeStyle { width: w, ink: c, caps: ui.CAP_ROUND }
}

priv fn pt(x: f32, y: f32) -> ui.canvas.Pt { ui.canvas.Pt.new(x, y) }

priv fn tint(i: u64) -> ui.Color {
    match i { 0 => RED, 1 => BLUE, 2 => AMBER, 3 => MINT, _ => WHITE }
}

// Each ticket keeps its eyes and color all the way through the comparison graph.
priv fn sprite(mut v: ui.View<bloodshot.PreviewMsg>, t: u64, i: u64, x: f32, y: f32, size: f32) {
    let u = size / 100.0
    let b = if t >= bloodshot.ms(6000) && t < bloodshot.ms(21000) { 0 } else { (t / 1000000 + i * 743) % 2440 }
    let blink = 1.0 - 0.92 * (shift(bloodshot.ms(b), 2200, 90) - shift(bloodshot.ms(b), 2310, 120))
    let bob = std.f32.sin(bloodshot.secs(t) * 4.0 + i.to_f32()) * u * 2.0
    let top = y - 50.0 * u + bob
    tile(mut v, "body$i", x - 50.0 * u, top, size, size, 21.0 * u, tint(i))
    for j in 0..2 {
        let ex = x + (j.to_f32() * 36.0 - 18.0) * u
        let h = (if i == 3 { 7.0 } else { 25.0 }) * u * blink
        tile(mut v, "eye$i.$j", ex - 6.0 * u, top + 42.0 * u - h * 0.5, 12.0 * u, h, 4.0 * u, BLACK)
    }
    if i == 0 {
        tile(mut v, "mouth$i", x - 10.0 * u, top + 63.0 * u, 20.0 * u, 22.0 * u, 10.0 * u, BLACK)
    } else {
        tile(mut v, "mouth$i", x - 12.0 * u, top + 67.0 * u, 24.0 * u, 6.0 * u, 3.0 * u, BLACK)
    }
}

priv fn cold_open(mut v: ui.View<bloodshot.PreviewMsg>, mut st: bloodshot.Stage, t: u64) {
    let loud = t < bloodshot.ms(3000)
    let start: u64 = if loud { 0 } else { 3000 }
    let c = if loud { RED } else { MINT }
    let arrive = enter(t, start, 540)
    let settle = shift(t, start + 720, 490)
    let time = bloodshot.secs(t)
    let shake = if loud { 5.0 * std.f32.sin(time * 63.0) * (1.0 - settle) } else { 0.0 }
    let y = 157.0 - 30.0 * settle + 42.0 * (1.0 - arrive)
    let x = 480.0 + shake + (if loud { 14.0 * (enter(t, 1000, 160) + enter(t, 1090, 160)) } else { 0.0 })
    let sk = bloodshot.Sketch.new()
    if loud {
        for k in 0..44 {
            let a = k.to_f32() * 0.1427997 + time * 0.09
            let r = 95.0 + 8.0 * std.f32.cos(a * 6.0)
            let m = r + 10.0 + (k % 3).to_f32() * 11.0 + 12.0 * std.f32.sin(time * 10.0 + a)
            let ink = bloodshot.with_alpha(c, 0.9 * (1.0 - settle))
            sk.line(pt(480.0 + r * std.f32.cos(a), y + r * std.f32.sin(a)),
                pt(480.0 + m * std.f32.cos(a), y + m * std.f32.sin(a)), pen(2.8, ink))
        }
        if settle > 0.0 {
            for i in 0..21 {
                let dx = 340.0 + i.to_f32() * 14.0
                let len: f32 = if i == 10 { 24.0 } else { 7.0 }
                sk.line(pt(dx, 210.0), pt(dx, 210.0 + len), pen(1.5, bloodshot.with_alpha(GRAY, settle)))
            }
            sk.line(pt(480.0, 209.0), pt(x, 209.0), pen(5.0, RED))
        }
    } else {
        for i in 0..3 {
            let radius = 70.0 + 28.0 * i.to_f32() + 12.0 * std.f32.sin(time * 2.3)
            sk.arc(pt(x, y), radius, 0.0, 6.28318, pen(1.5, bloodshot.with_alpha(MINT, 0.28 - 0.07 * i.to_f32())))
        }
    }
    strokes(mut v, sk)
    if !loud {
        for i in 0..2 {
            let d = enter(t, 4000 + 250 * i, 510)
            let dir: f32 = if i == 0 { -1.0 } else { 1.0 }
            let left = 410.0 + dir * d * 183.0
            tile(mut v, "card$i", left, y - 43.0, 140.0, 88.0, 11.0, bloodshot.with_alpha(MINT, d))
            tile(mut v, "strip$i", left, y - 27.0, 140.0, 15.0, 0.0, BLACK)
            tile(mut v, "chip$i", left + 14.0, y + 3.0, 27.0, 20.0, 4.0, BLACK)
            for k in 0..4 {
                tile(mut v, "dot$i.$k", left + 81.0 + k.to_f32() * 11.0, y + 17.0, 6.0, 6.0, 3.0, BLACK)
            }
        }
    }
    sprite(mut v, t, if loud { 0 } else { 3 }, x, y, 94.0 + arrive * 28.0)
    let headline = if loud { "EMERGENCY!!!" } else { "No rush." }
    title(mut v, mut st, "shout", headline, 480.0 - shake, 266.0 - settle * 23.0, if loud { 102.0 } else { 96.0 }, c)
    let line = if loud { "The logo on my profile is two pixels off." } else { "We have been charging every card twice." }
    title(mut v, mut st, "line", line, 480.0, 390.0 + (1.0 - settle) * 18.0, 38.0, bloodshot.with_alpha(WHITE, settle))
}

priv fn subject(i: u64) -> str {
    match i {
        0 => "Logo two pixels off"
        1 => "Private invoices exposed"
        2 => "Projector broken"
        3 => "Every card charged twice"
        _ => "Missing emoji"
    }
}

// Zero-based row of each input, inverted from the two recorded rankings.
priv fn row(i: u64, harm: bool) -> u64 {
    let alarm: [u64; 5] = [0, 4, 1, 3, 2]
    let impact: [u64; 5] = [4, 1, 2, 0, 3]
    if harm { impact[i] } else { alarm[i] }
}

priv fn queue(mut v: ui.View<bloodshot.PreviewMsg>, mut st: bloodshot.Stage, t: u64) {
    let harm = t >= bloodshot.ms(10000)
    let show = fade(t, 8390, 170) - fade(t, 10740, 160) + fade(t, 11900, 170)
    let line = if harm { "Which issue hurts customers most?" } else { "Who sounds the most panicked?" }
    let color = if harm { MINT } else { RED }
    let cue: u64 = if harm { 10000 } else { 6000 }
    title(mut v, mut st, "question", line, 480.0, 34.0 + 17.0 * (1.0 - enter(t, cue, 360)), 47.0, WHITE)
    let bar = 22.0 + 58.0 * enter(t, cue, 530)
    tile(mut v, "underline", 480.0 - bar, 107.0, bar * 2.0, 4.0, 2.0, color)
    for j in 0..5 {
        let y = 170.0 + 70.0 * j.to_f32()
        words(mut v, mut st, "rank$j", "0${j+1}", 209.0, y - 14.0, 22.0, bloodshot.with_alpha(GRAY, show), ui.FACE_MONO, true)
    }
    let opaque = 1.0 - fade(t, 7680, 180) + fade(t, 8520, 150) - fade(t, 10800, 170) + fade(t, 11900, 150)
    let sk = bloodshot.Sketch.new()
    for i in 0..5 {
        let from = if harm { row(i, false) } else { i }
        let to = row(i, harm)
        let angle: f32 = if i == 3 || i == 1 { 1.0 } else { -1.0 }
        let at: u64 = if harm { 10900 + i * 50 } else { 7770 + i * 45 }
        let span: u64 = if harm { 900 } else { 680 }
        let prev = pt(280.0, 170.0 + from.to_f32() * 70.0)
        for j in 0..13 {
            let p = shift(t, at + (12 - j) * 15, span)
            let pos = pt(280.0 + (195.0 + angle * 99.0) * std.f32.sin(p * 3.141593),
                170.0 + 70.0 * (from.to_f32() + (to.to_f32() - from.to_f32()) * p))
            if j > 0 && p > 0.0 && p < 1.0 {
                let strength = j.to_f32() / 12.0
                sk.line(prev, pos, pen(1.0 + 9.0 * strength, bloodshot.with_alpha(tint(i), strength * 0.8)))
            }
            prev = pos
        }
    }
    strokes(mut v, sk)
    for k in 0..5 {
        let order: [u64; 5] = [2, 4, 1, 0, 3]
        let i = order[k]
        let a = shift(t, 6000 + 125 * i, 440)
        let panic = shift(t, 7770 + 45 * i, 680)
        let change = shift(t, 10900 + 50 * i, 900)
        let r = i.to_f32() + (row(i, false).to_f32() - i.to_f32()) * panic
        let y = 170.0 + 70.0 * (r + (row(i, true).to_f32() - r) * change)
        let bow: f32 = if i == 3 || i == 1 { 1.0 } else { -1.0 }
        let travel = std.f32.sin(change * 3.141593) + std.f32.sin(panic * 3.141593)
        let x = 245.0 + bow * 99.0 * travel + (1.0 - a) * 134.0
        let ink = if i == 0 { bloodshot.mix_color(RED, WHITE, 0.12) } else if i == 3 { MINT } else { WHITE }
        let bg = bloodshot.mix_color(PANEL, tint(i), if i == 0 || i == 3 { 0.055 } else { 0.0 })
        let style = v.style(ui.Style { opacity: a })
        let opacity = ui.clamp01(opaque)
        v.stack("ticket$i", ui.Box { style, w: ui.Sizing.Fill, h: ui.Sizing.Fill }) { mut v =>
            tile(mut v, "row$i", x, y - 30.0, 507.0, 60.0, 14.0, bloodshot.with_alpha(bg, 0.02 + opacity * 0.98))
            sprite(mut v, t, i, x + 35.0 + 195.0 * travel, y, 39.0 + travel * 13.0)
            words(mut v, mut st, "subject$i", subject(i), x + 75.0, y - 18.0, 28.0,
                bloodshot.with_alpha(ink, 0.01 + 0.99 * opacity), ui.FACE_SEMIBOLD, false)
        }
    }
}

priv fn punchline(mut v: ui.View<bloodshot.PreviewMsg>, mut st: bloodshot.Stage, t: u64) {
    let a = enter(t, 13000, 620)
    sprite(mut v, t, 3, 480.0, 150.0 + 36.0 * (1.0 - a), 150.0)
    title(mut v, mut st, "first", "“No rush.”", 480.0, 250.0, 82.0, MINT)
    title(mut v, mut st, "second", "First in line.", 480.0, 356.0, 53.0, bloodshot.with_alpha(WHITE, fade(t, 13300, 140)))
}

priv fn signature(mut v: ui.View<bloodshot.PreviewMsg>, mut st: bloodshot.Stage, t: u64, last: bool) {
    let start: u64 = if last { 28000 } else { 15000 }
    let a = enter(t, start, 720)
    let s = bloodshot.secs(t)
    let sk = bloodshot.Sketch.new()
    let base: f32 = if last { 123.0 } else { 158.0 }
    // Five bundles of filaments arrive at the wordmark in rank order.
    for k in 0..5 {
        let i = row(k, true)
        let phase = i.to_f32() * 1.256637 + s * 2.4
        for j in 0..7 {
            let dy = (j.to_f32() - 3.0) * 2.4
            let amplitude = 49.0 + (1.0 - a) * 46.0
            let p = 480.0 + (if last { 1.0 - enter(t, 31250, 90) } else { 0.0 })
            let w = 115.0 + 345.0 * (1.0 - a)
            let h = amplitude * std.f32.cos(phase)
            let mid = amplitude * std.f32.sin(phase)
            let ink = bloodshot.mix_color(tint(k), WHITE, j.to_f32() * 0.055)
            sk.bezier(pt(p - w, base + h + dy), pt(p - w * 0.5, base - h + dy), pt(p, base + mid + dy), pen(2.7, ink))
            sk.bezier(pt(p, base + mid + dy), pt(p + w * 0.5, base + mid * 2.0 + h + dy), pt(p + w, base - h + dy), pen(2.7, ink))
        }
    }
    strokes(mut v, sk)
    let y = base + 78.0 + (1.0 - a) * 34.0
    title(mut v, mut st, "name", "Bloodweave", 480.0, y, 100.0, WHITE)
    title(mut v, mut st, "tag", "Weave-8B, running locally in Blood.", 480.0, y + 130.0, 32.0, GRAY)
    if last {
        words(mut v, mut st, "url", "github.com/subtleGradient/bloodweave", 480.0, 408.0, 25.0,
            bloodshot.with_alpha(MINT, fade(t, 28300, 220)), ui.FACE_MONO, true)
        words(mut v, mut st, "license", "Weave-8B by Khaled Eltokhy   ·   CC BY-NC 4.0", 480.0, 477.0, 16.0, GRAY, ui.FACE_MEDIUM, true)
    }
}

priv fn node(i: u64, t: u64) -> ui.canvas.Pt {
    let angle = i.to_f32() * 1.256637 - 1.570796 + (bloodshot.secs(t) - 17.0) * 0.18
    let r = 171.0 - 74.0 * (1.0 - enter(t, 17000, 650))
    pt(254.0 + r * std.f32.cos(angle), 269.0 + r * std.f32.sin(angle))
}

priv fn graph(mut v: ui.View<bloodshot.PreviewMsg>, mut st: bloodshot.Stage, t: u64) {
    let sk = bloodshot.Sketch.new()
    let n: u64 = 0
    for i in 0..5 {
        for j in (i + 1)..5 {
            let p = node(i, t)
            let q = node(j, t)
            let m = pt((p.x + q.x) * 0.5, (p.y + q.y) * 0.5)
            let at = 17125 + n * 160
            let e = enter(t, at, 660)
            sk.bezier(p, m, q, ui.canvas.StrokeStyle { s1: e, ..pen(2.5, bloodshot.with_alpha(tint(i), 0.55)) })
            let f = fade(t, at + 1160, 850) * 1.45
            if f > 0.0 && f < 1.45 {
                sk.pulse(p, m, q, f - 0.45, f, 65.0, pen(6.0, tint(j)))
            }
            n += 1
        }
    }
    strokes(mut v, sk)
    for i in 0..5 {
        let p = node(i, t)
        sprite(mut v, t, i, p.x, p.y, 61.0)
    }
    for j in 0..3 {
        let txt = match j { 0 => "5 tickets.", 1 => "10 pairs.", _ => "1 ranking." }
        let at: u64 = match j { 0 => 17000, 1 => 17800, _ => 19100 }
        let a = enter(t, at, 640)
        words(mut v, mut st, "result$j", txt, 526.0 + (1.0 - a) * 56.0, 132.0 + 85.0 * j.to_f32(), 63.0,
            bloodshot.with_alpha(if j == 2 { MINT } else { WHITE }, a), ui.FACE_BOLD, false)
    }
}

priv fn terminal(mut v: ui.View<bloodshot.PreviewMsg>, mut st: bloodshot.Stage, t: u64) {
    let ready = t >= bloodshot.ms(25000)
    title(mut v, mut st, "policy", "Now rank interest rate decisions.", 480.0, 55.0, 45.0, WHITE)
    tile(mut v, "terminal", 79.0, 154.0, 802.0, 221.0, 17.0, PANEL)
    for i in 0..3 {
        let lines = ["build/bloodweave policy.json \\", "  --criterion \"A favors tighter monetary policy than B\"", "\"ranking\": [1, 2, 0]"]
        let text = lines[i]
        let at: u64 = match i { 0 => 21100, 1 => 22000, _ => 25000 }
        let span: u64 = match i { 0 => 800, 1 => 1830, _ => 250 }
        let n = (fade(t, at, span) * text.len.to_f32()).to_u64()
        let y: f32 = match i { 0 => 193.0, 1 => 236.0, _ => 307.0 }
        let color = match i { 0 => WHITE, 1 => AMBER, _ => MINT }
        let typed = text[0..n]
        if t >= bloodshot.ms(at) && (n < text.len || (i == 1 && !ready && (t / 200000000) % 2 == 0)) {
            typed.push("▏")
        }
        words(mut v, mut st, "cmd$i", typed, 112.0, y, 21.0, bloodshot.with_alpha(color, fade(t, at, 85)), ui.FACE_MONO, false)
    }
    for i in 0..3 {
        let name = match i { 0 => "Cut", 1 => "Raise", _ => "Hold" }
        let rank: u64 = match i { 0 => 2, 1 => 0, _ => 1 }
        let a = shift(t, 25000 + i * 140, 770)
        let x = 240.0 + 240.0 * (i.to_f32() + (rank.to_f32() - i.to_f32()) * a)
        let y = 424.0 + (if i == 0 { 43.0 } else { -28.0 }) * std.f32.sin(3.141593 * a)
        let label = if t >= bloodshot.ms(26200) { "${rank+1}. $name" } else { name }
        title(mut v, mut st, "policy$i", label, x, y, 36.0, if i == 1 { MINT } else { WHITE })
    }
}

@derive(Copy)
pub struct Film { pub duration: u64 }

impl bloodshot.Painter for Film {
    fn draw(f: Film, sample: bloodshot.Sample, mut st: bloodshot.Stage, mut v: ui.View<bloodshot.PreviewMsg>) {
        let t = std.num.min(sample.t_ns, f.duration)
        let style = v.style(ui.Style { bg: .Some(BLACK) })
        v.stack("root", ui.Box { style, w: ui.Sizing.Fill, h: ui.Sizing.Fill }) { mut v =>
            if t < bloodshot.ms(6000) { cold_open(mut v, mut st, t) }
            else if t < bloodshot.ms(13000) { queue(mut v, mut st, t) }
            else if t < bloodshot.ms(15000) { punchline(mut v, mut st, t) }
            else if t < bloodshot.ms(17000) { signature(mut v, mut st, t, false) }
            else if t < bloodshot.ms(21000) { graph(mut v, mut st, t) }
            else if t < bloodshot.ms(28000) { terminal(mut v, mut st, t) }
            else { signature(mut v, mut st, t, true) }
        }
    }
}

priv fn movie() -> bloodshot.Scene<Film> needs { std.sys.Fs, bloodshot.TextHost } fails { bloodshot.Error } {
    let grid = bloodshot.BeatGrid.new(120.0)
    let duration = grid.beat_ns(64)
    let seq = bloodshot.Seq.new()
    let cuts: Vec<u64> = []
    let beats: [u64; 9] = [0, 6, 12, 20, 26, 30, 34, 42, 56]
    let labels = ["Emergency", "No rush", "Panic", "Harm", "First", "Bloodweave", "Pairs", "Policy", "Two pixels"]
    for i in 0..9 {
        let at = grid.beat_ns(beats[i])
        seq.seek(at)
        let _ = seq.beat(labels[i])
        if i > 0 { cuts.push(at) }
    }
    seq.seek(duration)
    let music = soundtrack()?
    bloodshot.Scene<Film> {
        title: "Bloodweave / Two pixels", duration_ns: duration, tl: seq.compile_timeline()?
        spec: bloodshot.CanvasSpec { shutter_samples: bloodshot.SubSamples(8u8), ..bloodshot.CanvasSpec.hd1080p60() }
        rig: Film { duration }, auto_glide: true, cuts: move cuts, audio: [bloodshot.AudioClip.single(music)]
    }
}

pub fn main() -> u8 {
    provide { bloodshot.FilmHost } {
        try { bloodshot.run_cli(movie()?) } catch {
            e => { std.sys.Stdio.eprintln("Bloodweave: ${e.detail}"); 1u8 }
        }
    }
}
