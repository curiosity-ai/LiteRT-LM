//! Records derivre 0.3.13 internals for the C# port's golden tests (driven by make_llguidance_golden.py).
//!
//! stdin: JSON list of {"rx": str, "strings": [hex]}; stdout: JSON list with, per regex, the input and
//!   error                   the RegexBuilder::mk_regex error (Display), or
//!   len, root, expr         ExprSet::len() and the root ExprRef after mk_regex, and expr_to_string(root)
//!   search_root, search     mk_regex_for_serach() of the same regex (if it builds)
//!   json_root, json         json_quote(root, JsonQuoteOptions::regular())
//!   matches, next_bytes     per string: is_match_bytes, and Debug of next_byte() of the state after the string
//!   stats                   Regex::stats() after all strings were matched
//!   json_matches            is_match of the JSON-quoted regex on the JSON-quoted strings (serde_json)
use derivre::{JsonQuoteOptions, RegexBuilder};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::Read;

#[derive(Deserialize)]
struct Case {
    rx: String,
    strings: Vec<String>,
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
}

fn main() {
    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap();
    let cases: Vec<Case> = serde_json::from_str(&input).unwrap();
    let mut out = vec![];
    for c in cases {
        let mut b = RegexBuilder::new();
        let e = match b.mk_regex(&c.rx) {
            Ok(e) => e,
            Err(err) => {
                out.push(json!({"rx": c.rx, "error": format!("{err}")}));
                continue;
            }
        };
        let mut r = json!({
            "rx": c.rx,
            "strings": c.strings,
            "len": b.exprset().len(),
            "root": e.as_u32(),
            "expr": b.exprset().expr_to_string_max_len(e, 300),
        });
        let strings: Vec<Vec<u8>> = c.strings.iter().map(|s| unhex(s)).collect();
        {
            let mut rx = b.to_regex(e);
            let mut matches = vec![];
            let mut next_bytes = vec![];
            for s in &strings {
                matches.push(rx.is_match_bytes(s));
                let s0 = rx.initial_state();
                let st = rx.transition_bytes(s0, s);
                next_bytes.push(format!("{:?}", rx.next_byte(st)));
            }
            r["matches"] = json!(matches);
            r["next_bytes"] = json!(next_bytes);
            r["stats"] = json!(rx.stats());
        }
        let opts = JsonQuoteOptions::regular();
        match b.json_quote(e, &opts) {
            Ok(j) => {
                r["json_root"] = json!(j.as_u32());
                r["json"] = json!(b.exprset().expr_to_string_max_len(j, 300));
                let mut rx = b.to_regex(j);
                let jm: Vec<Value> = strings
                    .iter()
                    .map(|s| match std::str::from_utf8(s) {
                        Ok(s) => json!(rx.is_match(&serde_json::to_string(s).unwrap())),
                        Err(_) => Value::Null,
                    })
                    .collect();
                r["json_matches"] = json!(jm);
            }
            Err(err) => {
                r["json_error"] = json!(format!("{err}"));
            }
        }
        match b.mk_regex_for_serach(&c.rx) {
            Ok(s) => {
                r["search_root"] = json!(s.as_u32());
                r["search"] = json!(b.exprset().expr_to_string_max_len(s, 300));
            }
            Err(err) => {
                r["search_error"] = json!(format!("{err}"));
            }
        }
        r["final_len"] = json!(b.exprset().len());
        out.push(r);
    }
    println!("{}", serde_json::to_string(&out).unwrap());
}
