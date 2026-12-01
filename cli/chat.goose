// cli/chat.goose -- the same engine, in a terminal UI.
//
//   goose run cli/chat.goose                    interactive
//   goose run cli/chat.goose -- --dump          one frame, as text
//   goose run cli/chat.goose -- --keys "hi\r" --dump   after that prompt
//
// A prompt field, a transcript that scrolls, and a status line. Enter sends a
// turn, Esc quits. The model keeps its context between turns and starts over
// when the window fills, which is what `facilities::generate` already does
// with a caller-owned model.
//
// The weights are synthesised from a seed, so the reply is arbitrary bytes:
// the transcript escapes them, which keeps the screen readable and every byte
// visible. A checkpoint would slot in behind the same call.

import std;
import os;
import tui from "ZHENGSY/goose-tui@v0.1.0";
import tensor from "../tensor";
import engine from "../engine";
import facilities from "../facilities";

let LOG_MAX:      i64 = 4096;
let REPLY_TOKENS: i64 = 24;

// The UI's own state. `field` holds a growable, so it is the last field; the
// model lives beside it in `main`, not inside, because a struct holds one
// resizable and `engine::Model` already has one.
struct Chat {
    log:     u8[..4096],
    log_len: i64,
    last:    i64,   // tokens produced by the previous turn
    turn:    i64,
    field:   tui::Input,
}

struct Opt {
    dump: bool,
    cols: i32,
    rows: i32,
    keys: u8[>..],   // last: the one resizable
}

fn demo_config() -> engine::ModelConfig {
    return engine::ModelConfig {
        n_vocab: 256, n_embd: 32, n_head: 4, n_layer: 2, n_ff: 64, n_ctx: 128,
        eps:     0.00001,
    };
}

fn main() {
    var o = chat_options();
    let cfg = demo_config();
    var m = engine::init(cfg, 7);
    var st = Chat {
        log:   [0; 4096], log_len: 0, last: 0, turn: 0,
        field: tui::input_new(),
    };
    banner(st);

    var t = tui::term();
    // A dump, or no terminal at all: draw once with the --keys input, then
    // print the screen. `goose run` with a pipe takes this path, so it needs
    // no pty and cannot hang.
    if o.dump || !tui::open(t) {
        var app = tui::app();
        var c = tui::canvas(o.cols, o.rows);
        tui::headless(app, c, o.keys[..], 2) { cv, ev =>
            update(app, m, st, ev);
            draw(cv, app, st, m.cfg, m.pos);
        };
        let s = tui::screen_text(c);
        if s.len > 0 { print(s[..s.len - 1]); }
        return;
    }

    var app = tui::app();
    var c = tui::canvas(t.w, t.h);
    tui::run(app, t, c) { cv, ev =>
        update(app, m, st, ev);
        draw(cv, app, st, m.cfg, m.pos);
    };
    tui::close(t);
}

// --- keys -------------------------------------------------------------------

fn update(app: tui::App&, m: engine::Model&, st: Chat&, ev: tui::Event) {
    if tui::key_is_any(ev, tui::Key.Esc) { tui::quit(app); return; }

    if tui::key_is_any(ev, tui::Key.Enter) {
        if st.field.text.len > 0 {
            // Copy the line out before touching the field: drawing a slice of
            // `st` while also mutating it is exactly what the borrow checker
            // refuses.
            var prompt: u8[>..] = [];
            prompt.append(st.field.text[..]);
            st.field.text.clear();
            st.field.cursor = 0;
            st.field.scroll = 0;
            respond(m, st, prompt[..]);
        }
        return;
    }

    tui::input_key(st.field, ev);
}

// --- generation -------------------------------------------------------------

fn respond(m: engine::Model&, st: Chat&, prompt: const u8[:]) {
    // The window is finite; a long conversation starts a new context rather
    // than silently dropping the beginning of this prompt.
    if m.pos + prompt.len + 8 >= m.cfg.n_ctx {
        engine::reset(m);
        log_add(st, "-- new context --\n");
    }
    // The transcript is a fixed buffer. Dropping it wholesale keeps the pane
    // alive without a second growable in the struct.
    if st.log_len > 3000 { st.log_len = 0; }

    log_add(st, "you> ");
    log_escaped(st, prompt);
    log_put(st, '\n');

    var gc = facilities::default_gen();
    gc.max_tokens = REPLY_TOKENS;

    var r = rng { s: 1234 + st.turn as u64 };
    var out: u8[>..] = [];
    let n = facilities::generate(m, prompt, gc, r, out);

    log_add(st, "bot> ");
    log_escaped(st, out[..]);
    log_put(st, '\n');
    st.last = n;
    st.turn += 1;
}

// --- drawing ----------------------------------------------------------------

fn draw(c: tui::Canvas&, app: tui::App&, st: Chat&, cfg: const engine::ModelConfig&,
        pos: i64) {
    let th = app.theme;
    let all = tui::rect(0, 0, c.w, c.h);
    let body, footer = tui::split_v(all, c.h - 2);
    let inner = tui::panel(c, body, " AIinGoose ", th);

    // The transcript fills what the input row does not.
    let log_r, input_r = tui::split_v(inner, inner.h - 2);
    tui::log_view(c, log_r, st.log[..st.log_len], tui::th_text(th));

    tui::hr(c, input_r, input_r.y, tui::th_border(th));
    tui::draw_text(c, input_r, input_r.x, input_r.y + 1, "> ", tui::th_key(th));
    let field_r = tui::rect(input_r.x + 2, input_r.y + 1, input_r.w - 2, 1);
    tui::set_cursor(app, tui::input(c, field_r, st.field, true, th));

    var left: u8[>..] = [];
    format(left, "pos ", pos, "/", cfg.n_ctx, "   last ", st.last, " tok");
    var right_s: u8[>..] = [];
    format(right_s, "vocab ", cfg.n_vocab, "  embd ", cfg.n_embd, "  layer ", cfg.n_layer);
    tui::status(c, tui::row_at(footer, 0, 2), left[..], right_s[..], th);
    tui::help(c, tui::row_at(footer, 1, 2),
              ["enter", "esc"], ["send", "quit"], th);
}

// --- transcript -------------------------------------------------------------

fn banner(st: Chat&) {
    log_add(st, "AIinGoose -- a transformer in Goose, weights from a seed\n");
    log_add(st, "the bytes are not language; escapes show exactly what was sampled\n");
    log_put(st, '\n');
}

fn log_put(st: Chat&, b: u8) {
    if st.log_len < LOG_MAX {
        st.log[st.log_len] = b;
        st.log_len += 1;
    }
}

fn log_add(st: Chat&, s: const u8[:]) {
    for i in s.len { log_put(st, s[i]); }
}

// Printable ASCII goes through; everything else is escaped, since a byte
// vocabulary can sample any of the 256 values.
fn log_escaped(st: Chat&, xs: const u8[:]) {
    for i in xs.len {
        let b = xs[i];
        if b == '\n' { log_add(st, "\\n"); }
        else if b == '\r' { log_add(st, "\\r"); }
        else if b == '\t' { log_add(st, "\\t"); }
        else if b == '\\' { log_add(st, "\\\\"); }
        else if b >= 32 && b < 127 { log_put(st, b); }
        else {
            log_add(st, "\\x");
            log_put(st, hex_digit(b >> 4));
            log_put(st, hex_digit(b & 15));
        }
    }
}

fn hex_digit(v: u8) -> u8 {
    if v < 10 { return '0' + v; }
    return 'a' + (v - 10);
}

// --- options ----------------------------------------------------------------

fn usage() {
    print("AIinGoose chat -- run it on a terminal");
    print("");
    print("usage: goose run cli/chat.goose -- [options]");
    print("");
    print("  --dump          print one frame instead of opening a terminal");
    print("  --keys KEYS     with --dump, feed these keys first (\\n \\r \\t \\e \\xHH)");
    print("  --cols N        dump width in cells (default 76)");
    print("  --rows N        dump height in cells (default 22)");
    print("  --help          this text");
}

fn chat_options() -> Opt {
    var o = Opt { dump: false, cols: 76, rows: 22, keys: [] };
    let argv = args();
    var i: i64 = 1;
    while i < argv.len {
        let a = argv[i];
        let has_next = i + 1 < argv.len;
        if a == "--dump" {
            o.dump = true;
        } else if a == "--keys" && has_next {
            i += 1;
            unescape(o.keys, argv[i]);
        } else if a == "--cols" && has_next {
            i += 1;
            let v, ok = parse_int(argv[i]);
            if ok && v > 0 { o.cols = v as i32; }
        } else if a == "--rows" && has_next {
            i += 1;
            let v, ok = parse_int(argv[i]);
            if ok && v > 0 { o.rows = v as i32; }
        } else if a == "--help" || a == "-h" {
            usage();
            exit(0);
        } else {
            print("error: unknown option: ", a);
            print("");
            usage();
            exit(2);
        }
        i += 1;
    }
    return o;
}

// Expands the escapes a --keys value needs: \n \r \t \e \\ and \xHH, so
// "--keys \"hi\r\"" types hi and Enter.
fn unescape(out: u8[>..]&, s: const u8[:]) {
    var i: i64 = 0;
    while i < s.len {
        let b = s[i];
        if b != '\\' || i + 1 >= s.len {
            out.push(b);
            i += 1;
            continue;
        }
        let e = s[i + 1];
        if e == 'n' { out.push('\n'); i += 2; }
        else if e == 'r' { out.push('\r'); i += 2; }
        else if e == 't' { out.push('\t'); i += 2; }
        else if e == 'e' { out.push('\x1b'); i += 2; }
        else if e == '\\' { out.push('\\'); i += 2; }
        else if e == 'x' && i + 3 < s.len {
            let hi, ok1 = hex_digit_of(s[i + 2]);
            let lo, ok2 = hex_digit_of(s[i + 3]);
            if ok1 && ok2 {
                out.push(hi * 16 + lo);
                i += 4;
            } else {
                out.push(b);
                i += 1;
            }
        } else {
            out.push(e);
            i += 2;
        }
    }
}

fn hex_digit_of(b: u8) -> u8, bool {
    if b >= '0' && b <= '9' { return b - '0', true; }
    if b >= 'a' && b <= 'f' { return b - 'a' + 10, true; }
    if b >= 'A' && b <= 'F' { return b - 'A' + 10, true; }
    return 0, false;
}
