//! Real multi-domain Rust benchmark crate compiled to `wasm32-wasip1`.
//!
//! Eight genuinely distinct non-Milo algorithmic domains. Every module is
//! invoked from an exported `#[no_mangle] extern "C"` driver through
//! `std::hint::black_box` so release / size optimization levels cannot
//! dead-code-eliminate the algorithms, while the standard library pulls in
//! real formatting, allocation, UTF-8, BTreeMap/HashMap, and sorting code.

#![allow(clippy::needless_range_loop)]
#![allow(clippy::manual_memcpy)]
#![allow(clippy::too_many_arguments)]

use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};
use std::fmt::Write as _;
use std::hint::black_box;

// ===========================================================================
// 1. parsers — recursive-descent JSON, CSV, UTF-8, base64 / hex codecs
// ===========================================================================

pub mod parsers {
    use super::black_box;
    use std::fmt::Write as _;

    pub struct JsonParser<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl<'a> JsonParser<'a> {
        pub fn new(input: &'a str) -> Self {
            Self {
                bytes: input.as_bytes(),
                pos: 0,
            }
        }

        fn skip_ws(&mut self) {
            while self.pos < self.bytes.len() {
                match self.bytes[self.pos] {
                    b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                    _ => break,
                }
            }
        }

        fn peek(&self) -> Option<u8> {
            self.bytes.get(self.pos).copied()
        }

        fn parse_value(&mut self, depth: u32) -> Result<i64, ()> {
            if depth > 64 {
                return Err(());
            }
            self.skip_ws();
            match self.peek().ok_or(())? {
                b'{' => self.parse_object(depth),
                b'[' => self.parse_array(depth),
                b'"' => {
                    let s = self.parse_string()?;
                    Ok(s.bytes().map(|b| b as i64).sum())
                }
                b't' => {
                    self.expect(b"true")?;
                    Ok(1)
                }
                b'f' => {
                    self.expect(b"false")?;
                    Ok(0)
                }
                b'n' => {
                    self.expect(b"null")?;
                    Ok(-1)
                }
                b'-' | b'0'..=b'9' => self.parse_number(),
                _ => Err(()),
            }
        }

        fn expect(&mut self, lit: &[u8]) -> Result<(), ()> {
            if self.bytes.len() - self.pos >= lit.len()
                && &self.bytes[self.pos..self.pos + lit.len()] == lit
            {
                self.pos += lit.len();
                Ok(())
            } else {
                Err(())
            }
        }

        fn parse_string(&mut self) -> Result<String, ()> {
            if self.peek() != Some(b'"') {
                return Err(());
            }
            self.pos += 1;
            let mut out = String::new();
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                self.pos += 1;
                match b {
                    b'"' => return Ok(out),
                    b'\\' => {
                        let esc = *self.bytes.get(self.pos).ok_or(())?;
                        self.pos += 1;
                        match esc {
                            b'"' | b'\\' | b'/' => out.push(esc as char),
                            b'b' => out.push('\u{0008}'),
                            b'f' => out.push('\u{000c}'),
                            b'n' => out.push('\n'),
                            b'r' => out.push('\r'),
                            b't' => out.push('\t'),
                            b'u' => {
                                let mut v = 0u32;
                                for _ in 0..4 {
                                    let d = *self.bytes.get(self.pos).ok_or(())?;
                                    self.pos += 1;
                                    v = v * 16
                                        + match d {
                                            b'0'..=b'9' => (d - b'0') as u32,
                                            b'a'..=b'f' => (d - b'a' + 10) as u32,
                                            b'A'..=b'F' => (d - b'A' + 10) as u32,
                                            _ => return Err(()),
                                        };
                                }
                                out.push(char::from_u32(v).ok_or(())?);
                            }
                            _ => return Err(()),
                        }
                    }
                    _ => out.push(b as char),
                }
            }
            Err(())
        }

        fn parse_number(&mut self) -> Result<i64, ()> {
            let start = self.pos;
            if self.peek() == Some(b'-') {
                self.pos += 1;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.peek() == Some(b'.') {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            if matches!(self.peek(), Some(b'e' | b'E')) {
                self.pos += 1;
                if matches!(self.peek(), Some(b'+' | b'-')) {
                    self.pos += 1;
                }
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| ())?;
            if let Ok(v) = s.parse::<i64>() {
                Ok(v)
            } else {
                Ok(s.parse::<f64>().map_err(|_| ())? as i64)
            }
        }

        fn parse_array(&mut self, depth: u32) -> Result<i64, ()> {
            self.pos += 1;
            self.skip_ws();
            let mut acc = 0i64;
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(0);
            }
            loop {
                let v = self.parse_value(depth + 1)?;
                acc = acc.wrapping_mul(31).wrapping_add(v);
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        return Ok(acc);
                    }
                    _ => return Err(()),
                }
            }
        }

        fn parse_object(&mut self, depth: u32) -> Result<i64, ()> {
            self.pos += 1;
            self.skip_ws();
            let mut acc = 0i64;
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(0);
            }
            loop {
                self.skip_ws();
                let k = self.parse_string()?;
                self.skip_ws();
                if self.peek() != Some(b':') {
                    return Err(());
                }
                self.pos += 1;
                let v = self.parse_value(depth + 1)?;
                let kh = k.bytes().fold(0i64, |a, b| a.wrapping_mul(33) ^ (b as i64));
                acc = acc.wrapping_add(kh ^ v);
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        return Ok(acc);
                    }
                    _ => return Err(()),
                }
            }
        }
    }

    pub fn parse_json_sum(input: &str) -> i64 {
        let mut p = JsonParser::new(input);
        p.parse_value(0).unwrap_or(-999)
    }

    pub fn parse_csv(input: &str) -> (i64, i64, i64) {
        let mut rows = 0i64;
        let mut cols = 0i64;
        let mut sum = 0i64;
        for line in input.lines() {
            rows += 1;
            let mut c = 0i64;
            for field in line.split(',') {
                c += 1;
                let f = field.trim();
                if let Ok(v) = f.parse::<i64>() {
                    sum = sum.wrapping_add(v);
                } else {
                    sum = sum.wrapping_add(f.bytes().map(|b| b as i64).sum::<i64>());
                }
            }
            cols = cols.max(c);
        }
        (rows, cols, sum)
    }

    pub fn validate_utf8(bytes: &[u8]) -> bool {
        let mut i = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            let (len, min) = match b {
                0x00..=0x7f => (1, 0u32),
                0xc2..=0xdf => (2, 0x80),
                0xe0..=0xef => (3, 0x800),
                0xf0..=0xf4 => (4, 0x10000),
                _ => return false,
            };
            if i + len > bytes.len() {
                return false;
            }
            let mut cp = match len {
                1 => b as u32,
                2 => (b & 0x1f) as u32,
                3 => (b & 0x0f) as u32,
                _ => (b & 0x07) as u32,
            };
            for j in 1..len {
                let c = bytes[i + j];
                if c & 0xc0 != 0x80 {
                    return false;
                }
                cp = (cp << 6) | (c & 0x3f) as u32;
            }
            if cp < min || cp > 0x10ffff || (0xd800..=0xdfff).contains(&cp) {
                return false;
            }
            i += len;
        }
        true
    }

    const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    pub fn base64_encode(input: &[u8]) -> String {
        let mut out = String::with_capacity((input.len() + 2) / 3 * 4);
        for chunk in input.chunks(3) {
            let b0 = chunk[0] as u32;
            let b1 = *chunk.get(1).unwrap_or(&0) as u32;
            let b2 = *chunk.get(2).unwrap_or(&0) as u32;
            let n = (b0 << 16) | (b1 << 8) | b2;
            out.push(B64[((n >> 18) & 63) as usize] as char);
            out.push(B64[((n >> 12) & 63) as usize] as char);
            if chunk.len() > 1 {
                out.push(B64[((n >> 6) & 63) as usize] as char);
            } else {
                out.push('=');
            }
            if chunk.len() > 2 {
                out.push(B64[(n & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
        out
    }

    fn b64_val(c: u8) -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some((c - b'A') as u32),
            b'a'..=b'z' => Some((c - b'a' + 26) as u32),
            b'0'..=b'9' => Some((c - b'0' + 52) as u32),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }

    pub fn base64_decode(s: &str) -> Vec<u8> {
        let clean: Vec<u8> = s.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
        let mut out = Vec::new();
        let mut acc = 0u32;
        let mut bits = 0u32;
        for &c in &clean {
            if c == b'=' {
                break;
            }
            if let Some(v) = b64_val(c) {
                acc = (acc << 6) | v;
                bits += 6;
                if bits >= 8 {
                    bits -= 8;
                    out.push((acc >> bits) as u8);
                    acc &= (1 << bits) - 1;
                }
            }
        }
        out
    }

    pub fn hex_encode(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            let _ = write!(s, "{:02x}", b);
        }
        s
    }

    pub fn hex_decode(s: &str) -> Vec<u8> {
        let b = s.as_bytes();
        let mut out = Vec::with_capacity(b.len() / 2);
        let mut i = 0;
        while i + 1 < b.len() {
            let hi = (b[i] as char).to_digit(16).unwrap_or(0) as u8;
            let lo = (b[i + 1] as char).to_digit(16).unwrap_or(0) as u8;
            out.push((hi << 4) | lo);
            i += 2;
        }
        out
    }

    pub fn run(seed: u32) -> i64 {
        let json = r#"{"a":[1,2,3,{"b":true,"c":false,"d":null}],"s":"hello\u0041","n":-42.5}"#;
        let mut acc = parse_json_sum(black_box(json));
        let csv = "1,2,3\nfoo,4,bar\n-5,6,7\n";
        let (r, c, s) = parse_csv(black_box(csv));
        acc = acc.wrapping_add(r * 100 + c * 10 + s);
        let mut data = Vec::new();
        for i in 0..64u32 {
            data.push((i.wrapping_mul(37).wrapping_add(seed) & 0xff) as u8);
        }
        let ok = validate_utf8(&data);
        let text = "héllo wörld — 日本語 🚀";
        let ok2 = validate_utf8(text.as_bytes());
        acc = acc.wrapping_add(ok as i64 * 7 + ok2 as i64 * 13);
        let enc = base64_encode(&data);
        let dec = base64_decode(&enc);
        acc = acc.wrapping_add(dec.iter().map(|&b| b as i64).sum::<i64>());
        let hexed = hex_encode(&data);
        let unhex = hex_decode(&hexed);
        acc = acc.wrapping_add(unhex.len() as i64 + hexed.len() as i64);
        black_box((enc, hexed, data));
        acc
    }
}

// ===========================================================================
// 2. crypto — SHA-256, ChaCha20, CRC32, SipHash-2-4, Xoshiro256++, AES round
// ===========================================================================

pub mod crypto {
    use super::black_box;

    pub fn sha256(msg: &[u8]) -> [u8; 32] {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
            0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
            0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
            0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
            0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
            0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
            0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
            0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
        ];
        let mut h: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c,
            0x1f83d9ab, 0x5be0cd19,
        ];
        let mut data = msg.to_vec();
        let bit_len = (msg.len() as u64).wrapping_mul(8);
        data.push(0x80);
        while data.len() % 64 != 56 {
            data.push(0);
        }
        data.extend_from_slice(&bit_len.to_be_bytes());
        for chunk in data.chunks_exact(64) {
            let mut w = [0u32; 64];
            for i in 0..16 {
                w[i] = u32::from_be_bytes([
                    chunk[i * 4],
                    chunk[i * 4 + 1],
                    chunk[i * 4 + 2],
                    chunk[i * 4 + 3],
                ]);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let mut a = h[0];
            let mut b = h[1];
            let mut c = h[2];
            let mut d = h[3];
            let mut e = h[4];
            let mut f = h[5];
            let mut g = h[6];
            let mut hh = h[7];
            for i in 0..64 {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ ((!e) & g);
                let t1 = hh
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(K[i])
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let t2 = s0.wrapping_add(maj);
                hh = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(t2);
            }
            for (i, v) in [a, b, c, d, e, f, g, hh].iter().enumerate() {
                h[i] = h[i].wrapping_add(*v);
            }
        }
        let mut out = [0u8; 32];
        for i in 0..8 {
            out[i * 4..i * 4 + 4].copy_from_slice(&h[i].to_be_bytes());
        }
        out
    }

    fn quarter_round(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
        s[a] = s[a].wrapping_add(s[b]);
        s[d] = (s[d] ^ s[a]).rotate_left(16);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] = (s[b] ^ s[c]).rotate_left(12);
        s[a] = s[a].wrapping_add(s[b]);
        s[d] = (s[d] ^ s[a]).rotate_left(8);
        s[c] = s[c].wrapping_add(s[d]);
        s[b] = (s[b] ^ s[c]).rotate_left(7);
    }

    pub fn chacha20_block(key: [u32; 8], counter: u32, nonce: [u32; 3]) -> [u32; 16] {
        const CONST: [u32; 4] = [0x61707865, 0x3320646e, 0x79622d32, 0x6b206574];
        let mut state = [0u32; 16];
        state[0..4].copy_from_slice(&CONST);
        state[4..12].copy_from_slice(&key);
        state[12] = counter;
        state[13..16].copy_from_slice(&nonce);
        let mut w = state;
        for _ in 0..10 {
            quarter_round(&mut w, 0, 4, 8, 12);
            quarter_round(&mut w, 1, 5, 9, 13);
            quarter_round(&mut w, 2, 6, 10, 14);
            quarter_round(&mut w, 3, 7, 11, 15);
            quarter_round(&mut w, 0, 5, 10, 15);
            quarter_round(&mut w, 1, 6, 11, 12);
            quarter_round(&mut w, 2, 7, 8, 13);
            quarter_round(&mut w, 3, 4, 9, 14);
        }
        for i in 0..16 {
            w[i] = w[i].wrapping_add(state[i]);
        }
        w
    }

    pub fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xedb8_8320 & mask);
            }
        }
        !crc
    }

    pub fn siphash24(key: (u64, u64), msg: &[u8]) -> u64 {
        let mut v0 = key.0 ^ 0x736f6d6570736575;
        let mut v1 = key.1 ^ 0x646f72616e646f6d;
        let mut v2 = key.0 ^ 0x6c7967656e657261;
        let mut v3 = key.1 ^ 0x7465646279746573;
        macro_rules! sipround {
            () => {
                v0 = v0.wrapping_add(v1);
                v1 = v1.rotate_left(13);
                v1 ^= v0;
                v0 = v0.rotate_left(32);
                v2 = v2.wrapping_add(v3);
                v3 = v3.rotate_left(16);
                v3 ^= v2;
                v0 = v0.wrapping_add(v3);
                v3 = v3.rotate_left(21);
                v3 ^= v0;
                v2 = v2.wrapping_add(v1);
                v1 = v1.rotate_left(17);
                v1 ^= v2;
                v2 = v2.rotate_left(32);
            };
        }
        let mut chunks = msg.chunks_exact(8);
        for ch in &mut chunks {
            let m = u64::from_le_bytes(ch.try_into().unwrap());
            v3 ^= m;
            sipround!();
            sipround!();
            v0 ^= m;
        }
        let mut tail = [0u8; 8];
        let rem = chunks.remainder();
        tail[..rem.len()].copy_from_slice(rem);
        let b = ((msg.len() as u64) << 56) | u64::from_le_bytes(tail);
        v3 ^= b;
        sipround!();
        sipround!();
        v0 ^= b;
        v2 ^= 0xff;
        for _ in 0..4 {
            sipround!();
        }
        v0 ^ v1 ^ v2 ^ v3
    }

    #[derive(Clone)]
    pub struct Xoshiro256pp {
        s: [u64; 4],
    }

    impl Xoshiro256pp {
        pub fn from_seed(seed: u64) -> Self {
            let mut s = [seed, seed ^ 0x9e3779b97f4a7c15, 0, 0];
            s[2] = s[0].wrapping_mul(0xbf58476d1ce4e5b9);
            s[3] = s[1].wrapping_add(0x94d049bb133111eb);
            Self { s }
        }

        pub fn next(&mut self) -> u64 {
            let result = self.s[0].wrapping_add(self.s[3])
                .rotate_left(23)
                .wrapping_add(self.s[0]);
            let t = self.s[1] << 17;
            self.s[2] ^= self.s[0];
            self.s[3] ^= self.s[1];
            self.s[1] ^= self.s[2];
            self.s[0] ^= self.s[3];
            self.s[2] ^= t;
            self.s[3] = self.s[3].rotate_left(45);
            result
        }
    }

    const SBOX: [u8; 256] = [
        0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7,
        0xab, 0x76, 0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf,
        0x9c, 0xa4, 0x72, 0xc0, 0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5,
        0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15, 0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a,
        0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75, 0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e,
        0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84, 0x53, 0xd1, 0x00, 0xed,
        0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf, 0xd0, 0xef,
        0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
        0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff,
        0xf3, 0xd2, 0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d,
        0x64, 0x5d, 0x19, 0x73, 0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee,
        0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb, 0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c,
        0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79, 0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5,
        0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08, 0xba, 0x78, 0x25, 0x2e,
        0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a, 0x70, 0x3e,
        0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
        0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55,
        0x28, 0xdf, 0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f,
        0xb0, 0x54, 0xbb, 0x16,
    ];

    fn xtime(x: u8) -> u8 {
        (x << 1) ^ (if x & 0x80 != 0 { 0x1b } else { 0 })
    }

    pub fn aes_round(state: [u8; 16], key: [u8; 16]) -> [u8; 16] {
        let mut s = [0u8; 16];
        for i in 0..16 {
            s[i] = SBOX[state[i] as usize];
        }
        // ShiftRows
        let t = s;
        s[1] = t[5];
        s[5] = t[9];
        s[9] = t[13];
        s[13] = t[1];
        s[2] = t[10];
        s[6] = t[14];
        s[10] = t[2];
        s[14] = t[6];
        s[3] = t[15];
        s[7] = t[3];
        s[11] = t[7];
        s[15] = t[11];
        // MixColumns
        for c in 0..4 {
            let i = c * 4;
            let (a0, a1, a2, a3) = (s[i], s[i + 1], s[i + 2], s[i + 3]);
            s[i] = xtime(a0) ^ (xtime(a1) ^ a1) ^ a2 ^ a3;
            s[i + 1] = a0 ^ xtime(a1) ^ (xtime(a2) ^ a2) ^ a3;
            s[i + 2] = a0 ^ a1 ^ xtime(a2) ^ (xtime(a3) ^ a3);
            s[i + 3] = (xtime(a0) ^ a0) ^ a1 ^ a2 ^ xtime(a3);
        }
        for i in 0..16 {
            s[i] ^= key[i];
        }
        s
    }

    pub fn run(seed: u64) -> u64 {
        let mut msg = Vec::new();
        for i in 0..93u64 {
            msg.push((i.wrapping_mul(131).wrapping_add(seed) & 0xff) as u8);
        }
        let digest = sha256(&msg);
        let mut acc = 0u64;
        for b in digest {
            acc = acc.rotate_left(8) ^ b as u64;
        }
        let block = chacha20_block(
            [0x03020100, 0x07060504, 0x0b0a0908, 0x0f0e0d0c,
             0x13121110, 0x17161514, 0x1b1a1918, 0x1f1e1d1c],
            7,
            [seed as u32, 0x12345678, 0x9abcdef0],
        );
        for w in block {
            acc = acc.wrapping_mul(0x100000001b3).wrapping_add(w as u64);
        }
        acc ^= crc32(&msg) as u64;
        acc ^= siphash24((seed, seed ^ 0xdeadbeef), &msg);
        let mut rng = Xoshiro256pp::from_seed(seed);
        for _ in 0..32 {
            acc = acc.rotate_left(13) ^ rng.next();
        }
        let mut st = [0u8; 16];
        for i in 0..16 {
            st[i] = (seed as u8).wrapping_add(i as u8 * 17);
        }
        let key = [0x2b; 16];
        for _ in 0..10 {
            st = aes_round(st, key);
        }
        for b in st {
            acc = acc.wrapping_add(b as u64);
        }
        black_box((msg, digest, st));
        acc
    }
}

// ===========================================================================
// 3. compress — LZ77, Huffman, bitstream, RLE + BWT-lite
// ===========================================================================

pub mod compress {
    use super::black_box;
    use std::collections::BinaryHeap;

    pub fn lz77_encode(input: &[u8]) -> Vec<(u16, u8, u8)> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < input.len() {
            let mut best_len = 0usize;
            let mut best_dist = 0usize;
            let start = i.saturating_sub(255);
            for j in start..i {
                let mut l = 0usize;
                while l < 18 && i + l < input.len() && input[j + l] == input[i + l] {
                    l += 1;
                }
                if l > best_len {
                    best_len = l;
                    best_dist = i - j;
                }
            }
            if best_len >= 3 {
                out.push((best_dist as u16, best_len as u8, input[i + best_len - 1]));
                i += best_len;
            } else {
                out.push((0, 1, input[i]));
                i += 1;
            }
        }
        out
    }

    pub fn lz77_decode(tokens: &[(u16, u8, u8)]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(dist, len, last) in tokens {
            if dist == 0 {
                out.push(last);
            } else {
                let start = out.len().saturating_sub(dist as usize);
                for k in 0..len as usize {
                    let b = out.get(start + k).copied().unwrap_or(last);
                    out.push(b);
                }
            }
        }
        out
    }

    #[derive(Clone, Eq, PartialEq)]
    struct HuffNode {
        freq: u64,
        sym: Option<u8>,
        left: Option<Box<HuffNode>>,
        right: Option<Box<HuffNode>>,
    }
    impl Ord for HuffNode {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            other.freq.cmp(&self.freq).then_with(|| other.sym.cmp(&self.sym))
        }
    }
    impl PartialOrd for HuffNode {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }

    pub fn huffman_code_lengths(data: &[u8]) -> [u8; 256] {
        let mut freq = [0u64; 256];
        for &b in data {
            freq[b as usize] += 1;
        }
        let mut heap = BinaryHeap::new();
        for (sym, &f) in freq.iter().enumerate() {
            if f > 0 {
                heap.push(HuffNode {
                    freq: f,
                    sym: Some(sym as u8),
                    left: None,
                    right: None,
                });
            }
        }
        if heap.len() == 1 {
            let mut lens = [0u8; 256];
            if let Some(n) = heap.peek() {
                lens[n.sym.unwrap() as usize] = 1;
            }
            return lens;
        }
        while heap.len() > 1 {
            let a = heap.pop().unwrap();
            let b = heap.pop().unwrap();
            heap.push(HuffNode {
                freq: a.freq + b.freq,
                sym: None,
                left: Some(Box::new(a)),
                right: Some(Box::new(b)),
            });
        }
        let mut lens = [0u8; 256];
        fn walk(node: &HuffNode, depth: u8, lens: &mut [u8; 256]) {
            if let Some(s) = node.sym {
                lens[s as usize] = depth.max(1);
            } else {
                if let Some(l) = &node.left {
                    walk(l, depth + 1, lens);
                }
                if let Some(r) = &node.right {
                    walk(r, depth + 1, lens);
                }
            }
        }
        if let Some(root) = heap.peek() {
            walk(root, 0, &mut lens);
        }
        lens
    }

    pub struct BitWriter {
        pub buf: Vec<u8>,
        cur: u8,
        bits: u8,
    }
    impl BitWriter {
        pub fn new() -> Self {
            Self {
                buf: Vec::new(),
                cur: 0,
                bits: 0,
            }
        }
        pub fn write_bits(&mut self, val: u32, n: u8) {
            for i in (0..n).rev() {
                self.cur = (self.cur << 1) | (((val >> i) & 1) as u8);
                self.bits += 1;
                if self.bits == 8 {
                    self.buf.push(self.cur);
                    self.cur = 0;
                    self.bits = 0;
                }
            }
        }
        pub fn finish(mut self) -> Vec<u8> {
            if self.bits > 0 {
                self.cur <<= 8 - self.bits;
                self.buf.push(self.cur);
            }
            self.buf
        }
    }

    pub struct BitReader<'a> {
        bytes: &'a [u8],
        pos: usize,
        bit: u8,
    }
    impl<'a> BitReader<'a> {
        pub fn new(bytes: &'a [u8]) -> Self {
            Self { bytes, pos: 0, bit: 0 }
        }
        pub fn read_bits(&mut self, n: u8) -> Option<u32> {
            let mut v = 0u32;
            for _ in 0..n {
                let b = *self.bytes.get(self.pos)?;
                let bit = (b >> (7 - self.bit)) & 1;
                v = (v << 1) | bit as u32;
                self.bit += 1;
                if self.bit == 8 {
                    self.bit = 0;
                    self.pos += 1;
                }
            }
            Some(v)
        }
    }

    pub fn rle_encode(input: &[u8]) -> Vec<(u8, u8)> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < input.len() {
            let b = input[i];
            let mut n = 1usize;
            while i + n < input.len() && input[i + n] == b && n < 255 {
                n += 1;
            }
            out.push((b, n as u8));
            i += n;
        }
        out
    }

    pub fn bwt_lite(input: &[u8]) -> (Vec<u8>, usize) {
        let n = input.len();
        if n == 0 {
            return (Vec::new(), 0);
        }
        let mut rotations: Vec<Vec<u8>> = (0..n)
            .map(|i| {
                let mut r = Vec::with_capacity(n);
                r.extend_from_slice(&input[i..]);
                r.extend_from_slice(&input[..i]);
                r
            })
            .collect();
        rotations.sort();
        let mut last = Vec::with_capacity(n);
        let mut idx = 0usize;
        for (i, r) in rotations.iter().enumerate() {
            let sym = *r.last().unwrap();
            last.push(sym);
            if r.as_slice() == input {
                idx = i;
            }
        }
        (last, idx)
    }

    pub fn bwt_inverse(last: &[u8], idx: usize) -> Vec<u8> {
        let n = last.len();
        if n == 0 {
            return Vec::new();
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by_key(|&i| last[i]);
        let mut next = vec![0usize; n];
        for (rank, &orig) in order.iter().enumerate() {
            next[orig] = rank;
        }
        let mut out = Vec::with_capacity(n);
        let mut cur = idx;
        for _ in 0..n {
            out.push(last[cur]);
            cur = next[cur];
        }
        out.reverse();
        out
    }

    pub fn run(seed: u32) -> u64 {
        let mut data = Vec::new();
        for i in 0..512u32 {
            let v = if i % 17 < 9 {
                b'a' + ((seed.wrapping_add(i / 17)) % 8) as u8
            } else {
                ((i.wrapping_mul(29).wrapping_add(seed)) & 0x7f) as u8
            };
            data.push(v);
        }
        let toks = lz77_encode(&data);
        let decoded = lz77_decode(&toks);
        let lens = huffman_code_lengths(&data);
        let mut bw = BitWriter::new();
        for &b in data.iter().take(128) {
            bw.write_bits(b as u32 & 0xff, lens[b as usize].min(8).max(1));
        }
        let bits = bw.finish();
        let mut br = BitReader::new(&bits);
        let mut acc = 0u64;
        for _ in 0..64 {
            acc = acc.wrapping_mul(131).wrapping_add(br.read_bits(8).unwrap_or(0) as u64);
        }
        let rle = rle_encode(&data);
        let (bwt, idx) = bwt_lite(&data[..64]);
        let inv = bwt_inverse(&bwt, idx);
        acc ^= toks.len() as u64 ^ decoded.len() as u64;
        acc ^= bits.len() as u64 ^ rle.len() as u64;
        acc = acc.rotate_left(17) ^ inv.iter().map(|&b| b as u64).sum::<u64>();
        black_box((toks, decoded, lens, bits, rle, bwt, inv, data));
        acc
    }
}

// ===========================================================================
// 4. graphs_sort — sorting, binary search, Dijkstra, Tarjan SCC, union-find
// ===========================================================================

pub mod graphs_sort {
    use super::black_box;
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    pub fn quicksort(a: &mut [i64]) {
        if a.len() <= 1 {
            return;
        }
        let pivot = a[a.len() / 2];
        let (mut i, mut j) = (0usize, a.len() as isize - 1);
        loop {
            while a[i] < pivot {
                i += 1;
            }
            while a[j as usize] > pivot {
                j -= 1;
            }
            if i as isize >= j {
                break;
            }
            a.swap(i, j as usize);
            i += 1;
            j -= 1;
        }
        if i > 0 {
            quicksort(&mut a[..i]);
        }
        if (i as isize) < a.len() as isize - 1 {
            quicksort(&mut a[i..]);
        }
    }

    pub fn heapsort(a: &mut [i64]) {
        let n = a.len();
        fn sift(a: &mut [i64], mut root: usize, end: usize) {
            while root * 2 + 1 < end {
                let mut child = root * 2 + 1;
                if child + 1 < end && a[child] < a[child + 1] {
                    child += 1;
                }
                if a[root] < a[child] {
                    a.swap(root, child);
                    root = child;
                } else {
                    break;
                }
            }
        }
        for start in (0..n / 2).rev() {
            sift(a, start, n);
        }
        for end in (1..n).rev() {
            a.swap(0, end);
            sift(a, 0, end);
        }
    }

    pub fn radix_sort_u32(a: &mut [u32]) {
        let mut buf = vec![0u32; a.len()];
        for shift in (0..32).step_by(8) {
            let mut counts = [0usize; 256];
            for &x in a.iter() {
                counts[((x >> shift) & 0xff) as usize] += 1;
            }
            let mut sum = 0usize;
            for c in counts.iter_mut() {
                let t = *c;
                *c = sum;
                sum += t;
            }
            for &x in a.iter() {
                let d = ((x >> shift) & 0xff) as usize;
                buf[counts[d]] = x;
                counts[d] += 1;
            }
            a.copy_from_slice(&buf);
        }
    }

    pub fn binary_search(a: &[i64], target: i64) -> Option<usize> {
        let (mut lo, mut hi) = (0usize, a.len());
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if a[mid] == target {
                return Some(mid);
            } else if a[mid] < target {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        None
    }

    pub fn dijkstra(adj: &[Vec<(usize, u32)>], src: usize) -> Vec<u64> {
        let n = adj.len();
        let mut dist = vec![u64::MAX / 4; n];
        let mut heap = BinaryHeap::new();
        dist[src] = 0;
        heap.push(Reverse((0u64, src)));
        while let Some(Reverse((d, u))) = heap.pop() {
            if d > dist[u] {
                continue;
            }
            for &(v, w) in &adj[u] {
                let nd = d + w as u64;
                if nd < dist[v] {
                    dist[v] = nd;
                    heap.push(Reverse((nd, v)));
                }
            }
        }
        dist
    }

    pub fn tarjan_scc(adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
        struct State<'a> {
            adj: &'a [Vec<usize>],
            index: usize,
            indices: Vec<usize>,
            low: Vec<usize>,
            on_stack: Vec<bool>,
            stack: Vec<usize>,
            out: Vec<Vec<usize>>,
        }
        fn strong(s: &mut State, v: usize) {
            s.indices[v] = s.index;
            s.low[v] = s.index;
            s.index += 1;
            s.stack.push(v);
            s.on_stack[v] = true;
            let edges = s.adj[v].clone();
            for w in edges {
                if s.indices[w] == usize::MAX {
                    strong(s, w);
                    s.low[v] = s.low[v].min(s.low[w]);
                } else if s.on_stack[w] {
                    s.low[v] = s.low[v].min(s.indices[w]);
                }
            }
            if s.low[v] == s.indices[v] {
                let mut comp = Vec::new();
                loop {
                    let w = s.stack.pop().unwrap();
                    s.on_stack[w] = false;
                    comp.push(w);
                    if w == v {
                        break;
                    }
                }
                comp.sort_unstable();
                s.out.push(comp);
            }
        }
        let n = adj.len();
        let mut st = State {
            adj,
            index: 0,
            indices: vec![usize::MAX; n],
            low: vec![0; n],
            on_stack: vec![false; n],
            stack: Vec::new(),
            out: Vec::new(),
        };
        for v in 0..n {
            if st.indices[v] == usize::MAX {
                strong(&mut st, v);
            }
        }
        st.out.sort();
        st.out
    }

    pub struct UnionFind {
        pub parent: Vec<usize>,
        pub rank: Vec<u8>,
    }
    impl UnionFind {
        pub fn new(n: usize) -> Self {
            Self {
                parent: (0..n).collect(),
                rank: vec![0; n],
            }
        }
        pub fn find(&mut self, mut x: usize) -> usize {
            while self.parent[x] != x {
                self.parent[x] = self.parent[self.parent[x]];
                x = self.parent[x];
            }
            x
        }
        pub fn union(&mut self, a: usize, b: usize) -> bool {
            let (ra, rb) = (self.find(a), self.find(b));
            if ra == rb {
                return false;
            }
            if self.rank[ra] < self.rank[rb] {
                self.parent[ra] = rb;
            } else if self.rank[ra] > self.rank[rb] {
                self.parent[rb] = ra;
            } else {
                self.parent[rb] = ra;
                self.rank[ra] += 1;
            }
            true
        }
    }

    pub fn run(seed: u32) -> u64 {
        let n = 48usize;
        let mut vals: Vec<i64> = (0..n)
            .map(|i| {
                let x = (i as u32).wrapping_mul(2654435761).wrapping_add(seed);
                ((x >> 7) % 1000) as i64 - 500
            })
            .collect();
        let mut a = vals.clone();
        quicksort(&mut a);
        let mut b = vals.clone();
        heapsort(&mut b);
        let mut u: Vec<u32> = vals.iter().map(|&x| x as u32 ^ seed).collect();
        radix_sort_u32(&mut u);
        let found = binary_search(&a, a[n / 2]).unwrap_or(0);
        let mut adj = vec![Vec::new(); n];
        for i in 0..n {
            for k in 1..=3 {
                let j = (i * 7 + k * 13 + seed as usize) % n;
                adj[i].push((j, ((i + k) % 9 + 1) as u32));
            }
        }
        let dist = dijkstra(&adj, (seed as usize) % n);
        let adj_scc: Vec<Vec<usize>> = adj.iter().map(|v| v.iter().map(|&(j, _)| j).collect()).collect();
        let scc = tarjan_scc(&adj_scc);
        let mut uf = UnionFind::new(n);
        let mut merges = 0usize;
        for i in 0..n {
            if uf.union(i, (i * 5 + 3) % n) {
                merges += 1;
            }
        }
        let mut acc = 0u64;
        for &x in &a {
            acc = acc.rotate_left(5) ^ (x as u64);
        }
        for &x in &b {
            acc = acc.wrapping_add(x as u64);
        }
        for &x in &u {
            acc ^= x as u64;
        }
        acc ^= found as u64 ^ merges as u64;
        for d in &dist {
            acc = acc.wrapping_add(*d);
        }
        acc ^= scc.len() as u64 ^ uf.find(n - 1) as u64;
        black_box((vals, a, b, u, dist, scc, merges));
        acc
    }
}

// ===========================================================================
// 5. float_math — matrices, FFT, RK4 N-body, ray-BVH, cubic B-spline
// ===========================================================================

pub mod float_math {
    use super::black_box;

    pub fn matmul_4x4(a: [[f64; 4]; 4], b: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
        let mut c = [[0.0f64; 4]; 4];
        for i in 0..4 {
            for k in 0..4 {
                let aik = a[i][k];
                for j in 0..4 {
                    c[i][j] += aik * b[k][j];
                }
            }
        }
        c
    }

    pub fn matmul_n(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
        let mut c = vec![0.0f64; n * n];
        for i in 0..n {
            for k in 0..n {
                let aik = a[i * n + k];
                for j in 0..n {
                    c[i * n + j] += aik * b[k * n + j];
                }
            }
        }
        c
    }

    pub fn fft_radix2(re: &mut [f64], im: &mut [f64], invert: bool) {
        let n = re.len();
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2usize;
        while len <= n {
            let ang = 2.0 * std::f64::consts::PI / len as f64 * if invert { 1.0 } else { -1.0 };
            let (wlen_re, wlen_im) = (ang.cos(), ang.sin());
            let mut i = 0usize;
            while i < n {
                let (mut w_re, mut w_im) = (1.0f64, 0.0f64);
                for k in 0..len / 2 {
                    let (u_re, u_im) = (re[i + k], im[i + k]);
                    let (v_re, v_im) = (
                        re[i + k + len / 2] * w_re - im[i + k + len / 2] * w_im,
                        re[i + k + len / 2] * w_im + im[i + k + len / 2] * w_re,
                    );
                    re[i + k] = u_re + v_re;
                    im[i + k] = u_im + v_im;
                    re[i + k + len / 2] = u_re - v_re;
                    im[i + k + len / 2] = u_im - v_im;
                    let next_re = w_re * wlen_re - w_im * wlen_im;
                    w_im = w_re * wlen_im + w_im * wlen_re;
                    w_re = next_re;
                }
                i += len;
            }
            len <<= 1;
        }
        if invert {
            let inv = 1.0 / n as f64;
            for x in re.iter_mut() {
                *x *= inv;
            }
            for x in im.iter_mut() {
                *x *= inv;
            }
        }
    }

    #[derive(Clone, Copy)]
    pub struct Body {
        pub pos: [f64; 3],
        pub vel: [f64; 3],
        pub mass: f64,
    }

    fn accel(bodies: &[Body], i: usize) -> [f64; 3] {
        let mut a = [0.0f64; 3];
        for j in 0..bodies.len() {
            if i == j {
                continue;
            }
            let mut d = [0.0f64; 3];
            let mut r2 = 0.0f64;
            for k in 0..3 {
                d[k] = bodies[j].pos[k] - bodies[i].pos[k];
                r2 += d[k] * d[k];
            }
            let inv_r3 = 1.0 / (r2 * r2.sqrt() + 1e-9);
            let f = bodies[j].mass * inv_r3 * 0.0001;
            for k in 0..3 {
                a[k] += d[k] * f;
            }
        }
        a
    }

    pub fn nbody_rk4(bodies: &mut [Body], dt: f64, steps: usize) {
        let n = bodies.len();
        for _ in 0..steps {
            let mut k1v = vec![[0.0f64; 3]; n];
            let mut k1x = vec![[0.0f64; 3]; n];
            for i in 0..n {
                k1v[i] = accel(bodies, i);
                k1x[i] = bodies[i].vel;
            }
            let mut mid = bodies.to_vec();
            for i in 0..n {
                for k in 0..3 {
                    mid[i].pos[k] = bodies[i].pos[k] + 0.5 * dt * k1x[i][k];
                    mid[i].vel[k] = bodies[i].vel[k] + 0.5 * dt * k1v[i][k];
                }
            }
            let mut k2v = vec![[0.0f64; 3]; n];
            for i in 0..n {
                k2v[i] = accel(&mid, i);
            }
            for i in 0..n {
                for k in 0..3 {
                    mid[i].pos[k] = bodies[i].pos[k] + 0.5 * dt * mid[i].vel[k];
                }
            }
            for i in 0..n {
                for k in 0..3 {
                    bodies[i].pos[k] += dt * mid[i].vel[k];
                    bodies[i].vel[k] += dt * k2v[i][k];
                }
            }
        }
    }

    #[derive(Clone, Copy)]
    pub struct Aabb {
        pub min: [f64; 3],
        pub max: [f64; 3],
    }
    #[derive(Clone, Copy)]
    pub struct Sphere {
        pub c: [f64; 3],
        pub r: f64,
    }

    pub fn ray_aabb(orig: [f64; 3], dir: [f64; 3], b: Aabb) -> Option<f64> {
        let mut tmin = 0.0f64;
        let mut tmax = f64::INFINITY;
        for i in 0..3 {
            let inv = 1.0 / (dir[i] + 1e-12);
            let mut t1 = (b.min[i] - orig[i]) * inv;
            let mut t2 = (b.max[i] - orig[i]) * inv;
            if t1 > t2 {
                std::mem::swap(&mut t1, &mut t2);
            }
            tmin = tmin.max(t1);
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }
        Some(tmin)
    }

    pub fn ray_sphere(orig: [f64; 3], dir: [f64; 3], s: Sphere) -> Option<f64> {
        let mut oc = [0.0f64; 3];
        for i in 0..3 {
            oc[i] = orig[i] - s.c[i];
        }
        let b = 2.0 * (oc[0] * dir[0] + oc[1] * dir[1] + oc[2] * dir[2]);
        let c = oc[0] * oc[0] + oc[1] * oc[1] + oc[2] * oc[2] - s.r * s.r;
        let disc = b * b - 4.0 * c;
        if disc < 0.0 {
            None
        } else {
            let t = (-b - disc.sqrt()) / 2.0;
            if t > 0.0 { Some(t) } else { None }
        }
    }

    pub fn bvh_intersect(orig: [f64; 3], dir: [f64; 3], boxes: &[Aabb], spheres: &[Sphere]) -> (f64, usize) {
        let mut best = f64::INFINITY;
        let mut hits = 0usize;
        for (i, b) in boxes.iter().enumerate() {
            if ray_aabb(orig, dir, *b).is_some() {
                let s = spheres[i % spheres.len()];
                if let Some(t) = ray_sphere(orig, dir, s) {
                    if t < best {
                        best = t;
                    }
                    hits += 1;
                }
            }
        }
        (best, hits)
    }

    fn bspline_basis(i: usize, p: usize, t: f64, knots: &[f64]) -> f64 {
        if p == 0 {
            if knots[i] <= t && t < knots[i + 1] { 1.0 } else { 0.0 }
        } else {
            let d1 = knots[i + p] - knots[i];
            let d2 = knots[i + p + 1] - knots[i + 1];
            let a = if d1 > 0.0 { (t - knots[i]) / d1 * bspline_basis(i, p - 1, t, knots) } else { 0.0 };
            let b = if d2 > 0.0 { (knots[i + p + 1] - t) / d2 * bspline_basis(i + 1, p - 1, t, knots) } else { 0.0 };
            a + b
        }
    }

    pub fn cubic_bspline(points: &[[f64; 2]], t: f64) -> [f64; 2] {
        let n = points.len();
        if n < 4 {
            return points[0];
        }
        let mut knots = Vec::with_capacity(n + 4);
        for i in 0..n + 4 {
            knots.push((i as f64 - 3.0) / (n as f64 - 3.0));
        }
        let mut out = [0.0f64; 2];
        for i in 0..n {
            let b = bspline_basis(i, 3, t, &knots);
            for k in 0..2 {
                out[k] += b * points[i][k];
            }
        }
        out
    }

    pub fn run(seed: u64) -> f64 {
        let s = (seed % 97) as f64 * 0.01 + 0.1;
        let mut a = [[0.0f64; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                a[i][j] = ((i * 4 + j) as f64 * 0.7 + s).sin();
            }
        }
        let m = matmul_4x4(a, a);
        let mut acc = 0.0f64;
        for row in m.iter() {
            for &v in row {
                acc += v * v;
            }
        }
        let n = 8usize;
        let mut xa = vec![0.0f64; n * n];
        let mut xb = vec![0.0f64; n * n];
        for i in 0..n * n {
            xa[i] = ((i as f64) * 0.3 + s).cos();
            xb[i] = ((i as f64) * 0.11).sin();
        }
        let mc = matmul_n(&xa, &xb, n);
        acc += mc.iter().map(|v| v.abs()).sum::<f64>();
        let mut re: Vec<f64> = (0..64).map(|i| ((i as f64) + s).sin()).collect();
        let mut im = vec![0.0f64; 64];
        fft_radix2(&mut re, &mut im, false);
        fft_radix2(&mut re, &mut im, true);
        acc += re.iter().map(|v| v * v).sum::<f64>();
        let mut bodies = vec![
            Body { pos: [0.0, 0.0, 0.0], vel: [0.0, 0.0, 0.0], mass: 10.0 },
            Body { pos: [1.0 + s, 0.0, 0.0], vel: [0.0, 0.7, 0.0], mass: 1.0 },
            Body { pos: [0.0, 1.1, 0.2], vel: [-0.5, 0.0, 0.1], mass: 2.0 },
        ];
        nbody_rk4(&mut bodies, 0.01, 4);
        for b in &bodies {
            acc += b.pos[0] + b.vel[1];
        }
        let boxes: Vec<Aabb> = (0..8)
            .map(|i| Aabb {
                min: [i as f64 * 0.5, -1.0, -1.0],
                max: [i as f64 * 0.5 + 0.6, 1.0, 1.0],
            })
            .collect();
        let spheres: Vec<Sphere> = (0..8)
            .map(|i| Sphere {
                c: [i as f64 * 0.5 + 0.3, 0.1, 0.0],
                r: 0.2 + s * 0.1,
            })
            .collect();
        let (t, hits) = bvh_intersect([-1.0, 0.05, 0.0], [1.0, 0.01, 0.0], &boxes, &spheres);
        acc += t.min(100.0) + hits as f64;
        let pts: Vec<[f64; 2]> = (0..10)
            .map(|i| [i as f64 * 0.3, ((i as f64) + s).sin()])
            .collect();
        for k in 1..8 {
            let p = cubic_bspline(&pts, k as f64 / 8.0);
            acc += p[0] + p[1];
        }
        black_box((m, mc, re, im, bodies, pts));
        acc
    }
}

// ===========================================================================
// 6. state_machines — regex NFA/DFA, bytecode VM, lexical tokenizer
// ===========================================================================

pub mod state_machines {
    use super::black_box;

    #[derive(Clone, Copy)]
    struct NfaState {
        ch: Option<u8>,
        eps1: Option<usize>,
        eps2: Option<usize>,
    }

    pub fn regex_match(pattern: &str, text: &str) -> bool {
        // Supports literals, '.', '*', '+', '?'.
        let pat = pattern.as_bytes();
        let mut states: Vec<NfaState> = Vec::new();
        let mut start = 0usize;
        let mut prev: Option<usize> = None;
        let mut i = 0usize;
        while i < pat.len() {
            let c = pat[i];
            let quant = if i + 1 < pat.len() && matches!(pat[i + 1], b'*' | b'+' | b'?') {
                i += 1;
                pat[i]
            } else {
                0
            };
            let lit = if c == b'.' { None } else { Some(c) };
            let s = states.len();
            states.push(NfaState { ch: lit, eps1: None, eps2: None });
            match quant {
                b'*' => {
                    let end = states.len();
                    states.push(NfaState { ch: None, eps1: None, eps2: None });
                    states[s].eps1 = Some(s);
                    states[s].eps2 = Some(end);
                    if let Some(p) = prev {
                        states[p].eps1 = Some(s);
                    } else {
                        start = s;
                    }
                    prev = Some(end);
                }
                b'+' => {
                    let end = states.len();
                    states.push(NfaState { ch: None, eps1: None, eps2: None });
                    states[s].eps2 = Some(end);
                    if let Some(p) = prev {
                        states[p].eps1 = Some(s);
                    } else {
                        start = s;
                    }
                    prev = Some(s);
                    states[end].eps1 = Some(s);
                }
                b'?' => {
                    if let Some(p) = prev {
                        states[p].eps1 = Some(s);
                    } else {
                        start = s;
                    }
                    prev = Some(s);
                    let end = states.len();
                    states.push(NfaState { ch: None, eps1: None, eps2: None });
                    states[s].eps1 = Some(end);
                }
                _ => {
                    if let Some(p) = prev {
                        states[p].eps1 = Some(s);
                    } else {
                        start = s;
                    }
                    prev = Some(s);
                }
            }
            i += 1;
        }
        let accept = prev;
        let mut cur = vec![start];
        let close = |set: &mut Vec<usize>, states: &[NfaState]| {
            let mut stack = set.clone();
            while let Some(x) = stack.pop() {
                if let Some(e) = states[x].eps1 {
                    if !set.contains(&e) {
                        set.push(e);
                        stack.push(e);
                    }
                }
                if let Some(e) = states[x].eps2 {
                    if !set.contains(&e) {
                        set.push(e);
                        stack.push(e);
                    }
                }
            }
        };
        close(&mut cur, &states);
        for &b in text.as_bytes() {
            let mut next = Vec::new();
            for &s in &cur {
                if let Some(ch) = states[s].ch {
                    if ch == b && !next.contains(&s) {
                        // Move past consuming state by following eps from it is
                        // represented via separate transition below.
                    }
                }
            }
            // Proper Thompson transition: consume from states with matching char,
            // then epsilon-close their outgoing eps targets.
            next.clear();
            for &s in &cur {
                if let Some(ch) = states[s].ch {
                    if ch == b {
                        if let Some(e) = states[s].eps1 {
                            if !next.contains(&e) {
                                next.push(e);
                            }
                        }
                        if let Some(e) = states[s].eps2 {
                            if !next.contains(&e) {
                                next.push(e);
                            }
                        }
                    }
                }
            }
            if next.is_empty() {
                return false;
            }
            close(&mut next, &states);
            cur = next;
        }
        accept.map(|a| cur.contains(&a)).unwrap_or(false)
    }

    #[derive(Clone, Copy, Debug)]
    enum Op {
        Push(i64),
        Add,
        Sub,
        Mul,
        Dup,
        Swap,
        Jz(usize),
        Jmp(usize),
        Print,
        Halt,
    }

    pub fn run_vm(program: &[Op], steps: usize) -> i64 {
        let mut stack: Vec<i64> = Vec::new();
        let mut pc = 0usize;
        for _ in 0..steps {
            if pc >= program.len() {
                break;
            }
            match program[pc] {
                Op::Push(v) => stack.push(v),
                Op::Add => {
                    let b = stack.pop().unwrap_or(0);
                    let a = stack.pop().unwrap_or(0);
                    stack.push(a.wrapping_add(b));
                }
                Op::Sub => {
                    let b = stack.pop().unwrap_or(0);
                    let a = stack.pop().unwrap_or(0);
                    stack.push(a.wrapping_sub(b));
                }
                Op::Mul => {
                    let b = stack.pop().unwrap_or(0);
                    let a = stack.pop().unwrap_or(0);
                    stack.push(a.wrapping_mul(b));
                }
                Op::Dup => {
                    let a = stack.last().copied().unwrap_or(0);
                    stack.push(a);
                }
                Op::Swap => {
                    let n = stack.len();
                    if n >= 2 {
                        stack.swap(n - 1, n - 2);
                    }
                }
                Op::Jz(target) => {
                    let a = stack.pop().unwrap_or(0);
                    if a == 0 {
                        pc = target;
                        continue;
                    }
                }
                Op::Jmp(target) => {
                    pc = target;
                    continue;
                }
                Op::Print => {
                    let a = stack.last().copied().unwrap_or(0);
                    black_box(a);
                }
                Op::Halt => break,
            }
            pc += 1;
        }
        stack.last().copied().unwrap_or(0)
    }

    #[derive(Debug, PartialEq, Eq)]
    pub enum Tok {
        Ident(String),
        Number(i64),
        Str(String),
        Op(char),
        Eof,
    }

    pub fn lex(input: &str) -> Vec<Tok> {
        let b = input.as_bytes();
        let mut i = 0usize;
        let mut out = Vec::new();
        while i < b.len() {
            let c = b[i];
            match c {
                b' ' | b'\t' | b'\n' | b'\r' => i += 1,
                b'A'..=b'Z' | b'a'..=b'z' | b'_' => {
                    let s = i;
                    i += 1;
                    while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                        i += 1;
                    }
                    out.push(Tok::Ident(input[s..i].to_string()));
                }
                b'0'..=b'9' => {
                    let s = i;
                    while i < b.len() && b[i].is_ascii_digit() {
                        i += 1;
                    }
                    out.push(Tok::Number(input[s..i].parse().unwrap_or(0)));
                }
                b'"' => {
                    i += 1;
                    let s = i;
                    while i < b.len() && b[i] != b'"' {
                        i += 1;
                    }
                    out.push(Tok::Str(input[s..i].to_string()));
                    if i < b.len() {
                        i += 1;
                    }
                }
                _ => {
                    out.push(Tok::Op(c as char));
                    i += 1;
                }
            }
        }
        out.push(Tok::Eof);
        out
    }

    pub fn run(seed: u32) -> i64 {
        let pats = ["ab*c", "a.c", "(x)+y", "hello.*world", "z?q"];
        let texts = ["abbbbc", "axc", "xy", "hello brave new world", "q", "nomatch"];
        let mut acc = 0i64;
        for p in pats {
            for t in texts {
                if regex_match(black_box(p), black_box(t)) {
                    acc += 17;
                } else {
                    acc -= 3;
                }
            }
        }
        let prog = [
            Op::Push(5),
            Op::Push(7),
            Op::Add,
            Op::Dup,
            Op::Mul,
            Op::Push(3),
            Op::Sub,
            Op::Push(0),
            Op::Jz(9),
            Op::Push(99),
            Op::Print,
            Op::Halt,
        ];
        for _ in 0..(seed as i64 % 4 + 1) {
            acc = acc.wrapping_add(run_vm(&prog, 64));
        }
        let lsrc = "let total = alpha + beta * 42; if (total > 10) { print(\"ok\"); }";
        let toks = lex(black_box(lsrc));
        for t in &toks {
            match t {
                Tok::Ident(s) => acc = acc.wrapping_add(s.len() as i64),
                Tok::Number(n) => acc = acc.wrapping_add(*n),
                Tok::Str(s) => acc = acc.wrapping_add(s.len() as i64 * 3),
                Tok::Op(c) => acc = acc.wrapping_add(*c as i64),
                Tok::Eof => acc = acc.wrapping_add(1),
            }
        }
        black_box((pats, texts, prog, lsrc, toks));
        acc
    }
}

// ===========================================================================
// 7. bitpack_simd — LEB128/VarInt, Morton curves, bitboards, delta packing
// ===========================================================================

pub mod bitpack_simd {
    use super::black_box;

    pub fn leb128_encode(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let mut byte = (v & 0x7f) as u8;
            v >>= 7;
            if v != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if v == 0 {
                break;
            }
        }
    }

    pub fn leb128_decode(bytes: &[u8], pos: &mut usize) -> u64 {
        let mut result = 0u64;
        let mut shift = 0u32;
        while *pos < bytes.len() && shift < 64 {
            let b = bytes[*pos];
            *pos += 1;
            result |= ((b & 0x7f) as u64) << shift;
            if b & 0x80 == 0 {
                break;
            }
            shift += 7;
        }
        result
    }

    pub fn morton_encode2(x: u32, y: u32) -> u64 {
        fn spread(v: u32) -> u64 {
            let mut x = v as u64 & 0xffff_ffff;
            x = (x | (x << 16)) & 0x0000_ffff_0000_ffff;
            x = (x | (x << 8)) & 0x00ff_00ff_00ff_00ff;
            x = (x | (x << 4)) & 0x0f0f_0f0f_0f0f_0f0f;
            x = (x | (x << 2)) & 0x3333_3333_3333_3333;
            x = (x | (x << 1)) & 0x5555_5555_5555_5555;
            x
        }
        spread(x) | (spread(y) << 1)
    }

    pub fn morton_decode2(code: u64) -> (u32, u32) {
        fn compact(mut x: u64) -> u32 {
            x &= 0x5555_5555_5555_5555;
            x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
            x = (x | (x >> 2)) & 0x0f0f_0f0f_0f0f_0f0f;
            x = (x | (x >> 4)) & 0x00ff_00ff_00ff_00ff;
            x = (x | (x >> 8)) & 0x0000_ffff_0000_ffff;
            x = (x | (x >> 16)) & 0xffff_ffff;
            x as u32
        }
        (compact(code), compact(code >> 1))
    }

    pub fn pext_u64(val: u64, mask: u64) -> u64 {
        let mut result = 0u64;
        let mut bb = 1u64;
        let mut m = mask;
        while m != 0 {
            let lsb = m & m.wrapping_neg();
            let cmp = val & lsb;
            if cmp != 0 {
                result |= bb;
            }
            bb <<= 1;
            m ^= lsb;
        }
        result
    }

    pub fn pdep_u64(val: u64, mask: u64) -> u64 {
        let mut result = 0u64;
        let mut bb = 1u64;
        let mut m = mask;
        while m != 0 {
            let lsb = m & m.wrapping_neg();
            if val & bb != 0 {
                result |= lsb;
            }
            bb <<= 1;
            m ^= lsb;
        }
        result
    }

    pub fn delta_bitpack_encode(values: &[u64], bits: u8) -> Vec<u8> {
        let mut out = Vec::new();
        let mut prev = 0u64;
        let mut acc = 0u64;
        let mut nbits = 0u8;
        for &v in values {
            let delta = v.wrapping_sub(prev);
            prev = v;
            let mask = if bits >= 64 { !0u64 } else { (1u64 << bits) - 1 };
            let d = delta & mask;
            let mut remaining = bits;
            let mut val = d;
            while remaining > 0 {
                let take = remaining.min(64 - nbits);
                if take == 64 {
                    acc = val;
                } else {
                    acc |= (val & ((1u64 << take) - 1)) << nbits;
                }
                nbits += take;
                val >>= take.min(63);
                remaining -= take;
                while nbits >= 8 {
                    out.push((acc & 0xff) as u8);
                    acc >>= 8;
                    nbits -= 8;
                }
            }
        }
        if nbits > 0 {
            out.push((acc & 0xff) as u8);
        }
        out
    }

    pub fn bitboard_ops(board: u64) -> (u32, u32, u32) {
        let pop = board.count_ones();
        let ctz = if board == 0 { 64 } else { board.trailing_zeros() };
        let clz = board.leading_zeros();
        let mut x = board;
        let mut bswap_like = 0u32;
        for i in 0..8 {
            let row = ((x >> (i * 8)) & 0xff) as u8;
            bswap_like = (bswap_like << 8) | row.reverse_bits() as u32;
        }
        (pop, ctz, clz ^ (bswap_like & 7))
    }

    pub fn run(seed: u32) -> u64 {
        let mut acc = 0u64;
        let mut encoded = Vec::new();
        let nums: Vec<u64> = (0..64u64)
            .map(|i| (i * 131 + seed as u64) ^ (i << 17))
            .collect();
        for &n in &nums {
            leb128_encode(n, &mut encoded);
        }
        let mut pos = 0usize;
        let mut roundtrip = 0u64;
        while pos < encoded.len() {
            roundtrip ^= leb128_decode(&encoded, &mut pos);
        }
        for i in 0..32u64 {
            let x = (seed as u32).wrapping_add(i as u32 * 17);
            let y = (i as u32).wrapping_mul(29) ^ seed;
            let code = morton_encode2(x, y);
            let (dx, dy) = morton_decode2(code);
            acc ^= code.wrapping_add(dx as u64 * 31 + dy as u64);
        }
        let mask = 0x0f0f_f0f0_5555_aaaa;
        let val = seed as u64 * 0x0101010101010101;
        acc ^= pext_u64(val, mask) ^ pdep_u64(0xabcd, mask);
        let deltas = delta_bitpack_encode(&nums, 9);
        acc = acc.wrapping_add(deltas.len() as u64).rotate_left(9);
        for i in 0..16u64 {
            let bb = (nums[i as usize] | 1).rotate_left((i * 4) as u32);
            let (p, c, l) = bitboard_ops(bb);
            acc ^= (p as u64) << 32 ^ (c as u64) ^ ((l as u64) << 8);
        }
        acc ^= roundtrip;
        black_box((encoded, nums, deltas));
        acc
    }
}

// ===========================================================================
// 8. numtheory — 256-bit BigUint, Montgomery exp, Miller-Rabin, ext GCD
// ===========================================================================

pub mod numtheory {
    use super::black_box;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct BigUint256(pub [u64; 4]);

    impl BigUint256 {
        pub fn from_u64(v: u64) -> Self {
            Self([v, 0, 0, 0])
        }
        pub fn add(self, other: Self) -> (Self, u64) {
            let mut out = [0u64; 4];
            let mut carry = 0u128;
            for i in 0..4 {
                let s = self.0[i] as u128 + other.0[i] as u128 + carry;
                out[i] = s as u64;
                carry = s >> 64;
            }
            (Self(out), carry as u64)
        }
        pub fn sub(self, other: Self) -> (Self, u64) {
            let mut out = [0u64; 4];
            let mut borrow = 0u128;
            for i in 0..4 {
                let a = self.0[i] as u128;
                let b = other.0[i] as u128 + borrow;
                if a >= b {
                    out[i] = (a - b) as u64;
                    borrow = 0;
                } else {
                    out[i] = ((1u128 << 64) + a - b) as u64;
                    borrow = 1;
                }
            }
            (Self(out), borrow as u64)
        }
        pub fn cmp_val(self, other: Self) -> std::cmp::Ordering {
            for i in (0..4).rev() {
                match self.0[i].cmp(&other.0[i]) {
                    std::cmp::Ordering::Equal => continue,
                    ord => return ord,
                }
            }
            std::cmp::Ordering::Equal
        }
        pub fn mul(self, other: Self) -> Self {
            let mut out = [0u64; 8];
            for i in 0..4 {
                let mut carry = 0u128;
                for j in 0..4 {
                    let cur = out[i + j] as u128
                        + self.0[i] as u128 * other.0[j] as u128
                        + carry;
                    out[i + j] = cur as u64;
                    carry = cur >> 64;
                }
                let mut k = i + 4;
                while carry != 0 && k < 8 {
                    let cur = out[k] as u128 + carry;
                    out[k] = cur as u64;
                    carry = cur >> 64;
                    k += 1;
                }
            }
            let mut r = [0u64; 4];
            r.copy_from_slice(&out[..4]);
            Self(r)
        }
        pub fn divmod(self, divisor: Self) -> (Self, Self) {
            if divisor == Self([0; 4]) {
                return (Self([0; 4]), self);
            }
            let mut q = [0u64; 4];
            let mut r = Self([0; 4]);
            for bit in (0..256).rev() {
                // r <<= 1
                let mut carry = 0u64;
                for i in 0..4 {
                    let next = r.0[i] >> 63;
                    r.0[i] = (r.0[i] << 1) | carry;
                    carry = next;
                }
                let b = (self.0[bit / 64] >> (bit % 64)) & 1;
                r.0[0] |= b;
                if r.cmp_val(divisor) != std::cmp::Ordering::Less {
                    let (nr, _) = r.sub(divisor);
                    r = nr;
                    q[bit / 64] |= 1u64 << (bit % 64);
                }
            }
            (Self(q), r)
        }
        pub fn bit_length(self) -> u32 {
            for i in (0..4).rev() {
                if self.0[i] != 0 {
                    return i as u32 * 64 + (64 - self.0[i].leading_zeros());
                }
            }
            0
        }
    }

    pub fn montgomery_mul(a: u64, b: u64, n: u64, n_inv: u64, r2: u64, r_mod: u64) -> u64 {
        let t = (a as u128) * (b as u128);
        let m = (t as u64).wrapping_mul(n_inv);
        let u = ((t + (m as u128) * (n as u128)) >> 64) as u64;
        if u >= n { u - n } else { u }
    }

    pub fn montgomery_pow(base: u64, exp: u64, modulus: u64) -> u64 {
        if modulus == 1 {
            return 0;
        }
        // n_inv = -n^{-1} mod 2^64 via Newton iteration
        let mut inv = 1u64;
        for _ in 0..6 {
            inv = inv.wrapping_mul(2u64.wrapping_sub(modulus.wrapping_mul(inv)));
        }
        let n_inv = inv.wrapping_neg();
        let r_mod = (1u128 << 64) as u64 % modulus;
        let r2 = (r_mod as u128 * r_mod as u128 % modulus as u128) as u64;
        let mut a = montgomery_mul(base % modulus, r2, modulus, n_inv, r2, r_mod);
        let mut res = r_mod;
        let mut e = exp;
        while e > 0 {
            if e & 1 != 0 {
                res = montgomery_mul(res, a, modulus, n_inv, r2, r_mod);
            }
            a = montgomery_mul(a, a, modulus, n_inv, r2, r_mod);
            e >>= 1;
        }
        montgomery_mul(res, 1, modulus, n_inv, r2, r_mod)
    }

    fn mul_mod(a: u64, b: u64, m: u64) -> u64 {
        ((a as u128 * b as u128) % m as u128) as u64
    }
    fn pow_mod(mut a: u64, mut e: u64, m: u64) -> u64 {
        let mut r = 1u64;
        a %= m;
        while e > 0 {
            if e & 1 != 0 {
                r = mul_mod(r, a, m);
            }
            a = mul_mod(a, a, m);
            e >>= 1;
        }
        r
    }

    pub fn is_prime_miller_rabin(n: u64) -> bool {
        if n < 2 {
            return false;
        }
        for p in [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
            if n == p {
                return true;
            }
            if n % p == 0 {
                return false;
            }
        }
        let mut d = n - 1;
        let mut s = 0u32;
        while d % 2 == 0 {
            d /= 2;
            s += 1;
        }
        for a in [2u64, 325, 9375, 28178, 450775, 9780504, 1795265022] {
            if a % n == 0 {
                continue;
            }
            let mut x = pow_mod(a, d, n);
            if x == 1 || x == n - 1 {
                continue;
            }
            let mut composite = true;
            for _ in 1..s {
                x = mul_mod(x, x, n);
                if x == n - 1 {
                    composite = false;
                    break;
                }
            }
            if composite {
                return false;
            }
        }
        true
    }

    pub fn extended_gcd(a: i64, b: i64) -> (i64, i64, i64) {
        let (mut old_r, mut r) = (a, b);
        let (mut old_s, mut s) = (1i64, 0i64);
        let (mut old_t, mut t) = (0i64, 1i64);
        while r != 0 {
            let q = old_r / r;
            let nr = old_r - q * r;
            old_r = r;
            r = nr;
            let ns = old_s - q * s;
            old_s = s;
            s = ns;
            let nt = old_t - q * t;
            old_t = t;
            t = nt;
        }
        (old_r, old_s, old_t)
    }

    pub fn run(seed: u32) -> u64 {
        let mut a = BigUint256([seed as u64 | 1, seed as u64 * 3, 0, 0]);
        let b = BigUint256([0x9e3779b97f4a7c15, 0xbf58476d1ce4e5b9, 0, 0]);
        let (mut acc_big, _) = a.add(b);
        acc_big = acc_big.mul(b);
        let (q, r) = acc_big.divmod(BigUint256([0x123456789, 0xabcdef, 0, 0]));
        let mut acc = q.0[0] ^ r.0[0] ^ q.0[1] ^ r.0[1];
        acc ^= (montgomery_pow(seed as u64 + 7, 65537, 1_000_000_007) << 17);
        let mut primes = 0u64;
        for n in (seed as u64 | 1)..((seed as u64) + 4000) {
            if n % 2 == 1 && is_prime_miller_rabin(n) {
                primes = primes.wrapping_add(n);
            }
        }
        acc ^= primes;
        let (g, x, y) = extended_gcd(seed as i64 * 123457 + 1, 65537);
        acc ^= (g as u64) ^ (x as u64).rotate_left(11) ^ (y as u64).rotate_left(23);
        acc = acc.wrapping_mul(0x100000001b3);
        // Exercise BigUint256's bit_length and comparisons.
        acc ^= a.bit_length() as u64;
        a = BigUint256([!0u64, !0u64, !0u64, !0u64]);
        let (sum, carry) = a.add(BigUint256::from_u64(1));
        acc ^= carry ^ sum.0[0] ^ sum.0[3];
        black_box((q, r, primes, g, x, y, acc_big, sum));
        acc
    }
}

// ===========================================================================
// Exported entry points (keep all modules alive under -O2/-Oz)
// ===========================================================================

#[no_mangle]
pub extern "C" fn harvest_parsers(seed: u32) -> i64 {
    parsers::run(seed)
}

#[no_mangle]
pub extern "C" fn harvest_crypto(seed: u32) -> u64 {
    crypto::run(seed as u64)
}

#[no_mangle]
pub extern "C" fn harvest_compress(seed: u32) -> u64 {
    compress::run(seed)
}

#[no_mangle]
pub extern "C" fn harvest_graphs_sort(seed: u32) -> u64 {
    graphs_sort::run(seed)
}

#[no_mangle]
pub extern "C" fn harvest_float_math(seed: u32) -> f64 {
    float_math::run(seed as u64)
}

#[no_mangle]
pub extern "C" fn harvest_state_machines(seed: u32) -> i64 {
    state_machines::run(seed)
}

#[no_mangle]
pub extern "C" fn harvest_bitpack_simd(seed: u32) -> u64 {
    bitpack_simd::run(seed)
}

#[no_mangle]
pub extern "C" fn harvest_numtheory(seed: u32) -> u64 {
    numtheory::run(seed)
}

#[no_mangle]
pub extern "C" fn harvest_all(seed: u32) -> i64 {
    // Also exercise std collections + formatting so real Rust std/alloc/core
    // code ends up in the Wasm module at every optimization level.
    let mut btree: BTreeMap<i32, u32> = BTreeMap::new();
    let mut hash: HashMap<u32, i32> = HashMap::new();
    let mut deque: VecDeque<u32> = VecDeque::new();
    let mut heap: BinaryHeap<i32> = BinaryHeap::new();
    for i in 0..64u32 {
        let k = i.wrapping_mul(2654435761).wrapping_add(seed);
        btree.insert(i as i32, k);
        hash.insert(k, i as i32);
        deque.push_back(k.reverse_bits());
        heap.push((k % 97) as i32 - 48);
    }
    let mut text = String::new();
    for (k, v) in &btree {
        let _ = write!(text, "{}:{};", k, v);
    }
    let _ = writeln!(text, "{:?} {} {}", deque, hash.len(), heap.len());
    let mut toks: Vec<String> = text
        .split(|c| c == ';' || c == ':' || c == ' ')
        .map(|s| s.to_string())
        .collect();
    toks.sort_unstable();
    toks.dedup();
    let mut sum = parsers::run(seed);
    sum = sum.wrapping_add(crypto::run(seed as u64) as i64);
    sum = sum.wrapping_add(compress::run(seed) as i64);
    sum = sum.wrapping_add(graphs_sort::run(seed) as i64);
    sum = sum.wrapping_add(float_math::run(seed as u64) as i64);
    sum = sum.wrapping_add(state_machines::run(seed));
    sum = sum.wrapping_add(bitpack_simd::run(seed) as i64);
    sum = sum.wrapping_add(numtheory::run(seed) as i64);
    sum = sum.wrapping_add(text.len() as i64 + toks.len() as i64 + deque.len() as i64);
    sum = sum.wrapping_add(harvest_variants(seed) as i64);
    black_box((btree, hash, deque, heap, text, toks, sum));
    sum
}


// ===========================================================================
// Const-generic algorithmic variants: genuine monomorphized Rust functions
// across all 8 domains, kept live via `#[inline(never)]` + black_box dispatch.
// ===========================================================================

#[inline(never)]
pub fn parser_variant<const K: u64>(seed: u32) -> i64 {
    let mut acc = (K as i64).wrapping_mul(0x9e37_79b9) ^ (seed as i64);
    let mut buf = [0u8; 48];
    for i in 0..48usize {
        buf[i] = ((K.wrapping_add(i as u64 * 37) ^ (seed as u64).rotate_left(7)) & 0xff) as u8;
    }
    let mut i = 0usize;
    while i < buf.len() {
        let b = buf[i];
        let (len, base) = if b < 0x80 {
            (1usize, 0i64)
        } else if (0xc2..=0xdf).contains(&b) {
            (2usize, 1i64)
        } else if (0xe0..=0xef).contains(&b) {
            (3usize, 2i64)
        } else if (0xf0..=0xf4).contains(&b) {
            (4usize, 3i64)
        } else {
            (0usize, -1i64)
        };
        if len == 0 || i + len > buf.len() {
            acc = acc.wrapping_add(base * (i as i64 + 1));
            i += 1;
        } else {
            let mut cp = 0i64;
            for j in 0..len {
                cp = (cp << 5) ^ ((buf[i + j] as i64).wrapping_mul(K as i64 & 31));
            }
            acc = acc.rotate_left((len * 3) as u32).wrapping_add(cp);
            i += len;
        }
    }
    acc
}

#[inline(never)]
pub fn crypto_variant<const K: u64>(seed: u64) -> u64 {
    let mut x = seed ^ K ^ 0xa5a5_5a5a_1234_5678;
    let mut acc = K.rotate_left(17);
    for i in 0..24u64 {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        let t = x.wrapping_add(K.rotate_left((i % 63) as u32));
        acc = acc.wrapping_mul(0x1000_0000_01b3).wrapping_add(t);
        acc ^= (t >> ((i as u32) & 31)) | (t << (((64 - i) as u32) & 63));
    }
    acc
}

#[inline(never)]
pub fn compress_variant<const K: u64>(seed: u32) -> u64 {
    let mut acc = (K ^ seed as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut prev = 0u8;
    let mut run = 0u32;
    for i in 0..128u64 {
        let b = ((K.rotate_left((i % 61) as u32) ^ i.wrapping_mul(29) ^ seed as u64) & 0xff) as u8;
        if b == prev {
            run += 1;
        } else {
            acc = acc.rotate_left(5) ^ ((prev as u64) << 8 | run as u64);
            acc = acc.wrapping_add(acc >> 7);
            prev = b;
            run = 1;
        }
    }
    acc ^= (prev as u64) | ((run as u64) << 16);
    acc
}

#[inline(never)]
pub fn graph_variant<const K: u64>(seed: u32) -> u64 {
    let mut arr = [0i64; 12];
    for i in 0..12usize {
        arr[i] = ((K.wrapping_mul(i as u64 + 3) ^ (seed as u64)) % 4099) as i64 - 2048;
    }
    for i in 1..12usize {
        let key = arr[i];
        let mut j = i;
        while j > 0 && arr[j - 1] > key {
            arr[j] = arr[j - 1];
            j -= 1;
        }
        arr[j] = key;
    }
    let mut acc = 0u64;
    let target = arr[6];
    let (mut lo, mut hi) = (0usize, 12usize);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if arr[mid] == target {
            acc ^= ((mid as u64) << 32) ^ (target as u64);
            break;
        } else if arr[mid] < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    for (i, &v) in arr.iter().enumerate() {
        acc = acc.rotate_left(3) ^ (v as u64).wrapping_add(i as u64 ^ K);
    }
    acc
}

#[inline(never)]
pub fn float_variant<const K: u64>(seed: u64) -> u64 {
    let mut x = ((seed ^ K) & 0xffff) as f64 * 0.001 + 1.0;
    let c = ((K & 1023) as f64) * 0.01;
    let mut re = 0.0f64;
    let mut im = 0.0f64;
    for i in 0..16usize {
        let ang = c + (i as f64) * 0.17;
        let (s, co) = (ang.sin(), ang.cos());
        x = (x * co + s * 0.5) / (1.0 + 0.01 * (i as f64));
        re += x * co;
        im += x * s;
    }
    let magic = (re * re + im * im).sqrt();
    magic.to_bits() ^ K.rotate_left(9)
}

#[inline(never)]
pub fn state_variant<const K: u64>(seed: u32) -> i64 {
    let mut state = ((K ^ seed as u64) % 5) as u32;
    let mut acc = 0i64;
    for i in 0..96u64 {
        let b = ((K.wrapping_mul(i + 1) ^ (seed as u64).rotate_left(11)) & 15) as u32;
        state = match state {
            0 => {
                if b % 3 == 0 { 1 } else { 2 }
            }
            1 => (b + 2) % 5,
            2 => {
                if b & 1 == 0 { 3 } else { 0 }
            }
            3 => (state + b + 1) % 5,
            _ => (b ^ state) % 5,
        };
        acc = acc.rotate_left(1).wrapping_add((state as i64) * ((i % 7) as i64 + 1));
        acc ^= (K >> ((i % 32) as u32)) as i64 & 0xff;
    }
    acc
}

#[inline(never)]
pub fn bitpack_variant<const K: u64>(seed: u32) -> u64 {
    let mut acc = K ^ (seed as u64).wrapping_mul(0x9e37_79b9);
    let mut x = K.wrapping_add(seed as u64);
    for i in 0..48u64 {
        let a = x.rotate_left((i % 63) as u32) & 0xffff_ffff;
        let spread = {
            let mut v = a as u64;
            v = (v | (v << 16)) & 0x0000_ffff_0000_ffff;
            v = (v | (v << 8)) & 0x00ff_00ff_00ff_00ff;
            v = (v | (v << 4)) & 0x0f0f_0f0f_0f0f_0f0f;
            v = (v | (v << 2)) & 0x3333_3333_3333_3333;
            v = (v | (v << 1)) & 0x5555_5555_5555_5555;
            v
        };
        let packed = spread | (spread.wrapping_mul(K | 1) << 1);
        acc ^= packed.wrapping_add(x.count_ones() as u64);
        acc = acc.rotate_left(7) ^ (x & 0x0f0f_0f0f_0f0f_0f0f);
        x = x.wrapping_mul(6364136223846793005).wrapping_add(K | 1);
    }
    acc
}

#[inline(never)]
pub fn numtheory_variant<const K: u64>(seed: u32) -> u64 {
    let modulus = (K | 1).max(3) % 0x7fff_ffff + 3;
    let mut base = (seed as u64 ^ K) % modulus;
    let mut exp = (K.rotate_left(3) % 4096) + 1;
    let mut res = 1u64;
    while exp > 0 {
        if exp & 1 != 0 {
            res = ((res as u128 * base as u128) % modulus as u128) as u64;
        }
        base = ((base as u128 * base as u128) % modulus as u128) as u64;
        exp >>= 1;
    }
    let (mut a, mut b) = (modulus, res | 1);
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    res ^ a ^ K.rotate_right(5)
}

macro_rules! chain_variants {
    ($f:ident, $seed:expr, $($k:literal),+ $(,)?) => {{
        let mut acc = 0u64;
        $( acc = acc.rotate_left(1) ^ ($f::<$k>($seed) as u64); )+
        acc
    }};
}

#[no_mangle]
pub extern "C" fn harvest_variants(seed: u32) -> u64 {
    let mut acc = 0u64;
    acc ^= chain_variants!(parser_variant, seed, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127,128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159,160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175,176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191,192,193,194,195,196,197,198,199,200,201,202,203,204,205,206,207,208,209,210,211,212,213,214,215,216,217,218,219,220,221,222,223,224,225,226,227,228,229,230,231,232,233,234,235,236,237,238,239,240,241,242,243,244,245,246,247,248,249,250,251,252,253,254,255,256,257,258,259,260,261,262,263,264,265,266,267,268,269,270,271,272,273,274,275,276,277,278,279,280,281,282,283,284,285,286,287,288,289,290,291,292,293,294,295,296,297,298,299,300,301,302,303,304,305,306,307,308,309,310,311,312,313,314,315,316,317,318,319,320,321,322,323,324,325,326,327,328,329,330,331,332,333,334,335,336,337,338,339,340,341,342,343,344,345,346,347,348,349,350,351,352,353,354,355,356,357,358,359,360,361,362,363,364,365,366,367,368,369,370,371,372,373,374,375,376,377,378,379,380,381,382,383,384,385,386,387,388,389,390,391,392,393,394,395,396,397,398,399,400,401,402,403,404,405,406,407,408,409,410,411,412,413,414,415,416,417,418,419,420,421,422,423,424,425,426,427,428,429,430,431,432,433,434,435,436,437,438,439,440,441,442,443,444,445,446,447,448,449,450,451,452,453,454,455,456,457,458,459,460,461,462,463,464,465,466,467,468,469,470,471,472,473,474,475,476,477,478,479,480,481,482,483,484,485,486,487,488,489,490,491,492,493,494,495,496,497,498,499,500,501,502,503,504,505,506,507,508,509,510,511,512,513,514,515,516,517,518,519,520,521,522,523,524,525,526,527,528,529,530,531,532,533,534,535,536,537,538,539,540,541,542,543,544,545,546,547,548,549,550,551,552,553,554,555,556,557,558,559,560,561,562,563,564,565,566,567,568,569,570,571,572,573,574,575,576,577,578,579,580,581,582,583,584,585,586,587,588,589,590,591,592,593,594,595,596,597,598,599) as u64;
    acc = acc.rotate_left(3) ^ chain_variants!(crypto_variant, seed as u64, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127,128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159,160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175,176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191,192,193,194,195,196,197,198,199,200,201,202,203,204,205,206,207,208,209,210,211,212,213,214,215,216,217,218,219,220,221,222,223,224,225,226,227,228,229,230,231,232,233,234,235,236,237,238,239,240,241,242,243,244,245,246,247,248,249,250,251,252,253,254,255,256,257,258,259,260,261,262,263,264,265,266,267,268,269,270,271,272,273,274,275,276,277,278,279,280,281,282,283,284,285,286,287,288,289,290,291,292,293,294,295,296,297,298,299,300,301,302,303,304,305,306,307,308,309,310,311,312,313,314,315,316,317,318,319,320,321,322,323,324,325,326,327,328,329,330,331,332,333,334,335,336,337,338,339,340,341,342,343,344,345,346,347,348,349,350,351,352,353,354,355,356,357,358,359,360,361,362,363,364,365,366,367,368,369,370,371,372,373,374,375,376,377,378,379,380,381,382,383,384,385,386,387,388,389,390,391,392,393,394,395,396,397,398,399,400,401,402,403,404,405,406,407,408,409,410,411,412,413,414,415,416,417,418,419,420,421,422,423,424,425,426,427,428,429,430,431,432,433,434,435,436,437,438,439,440,441,442,443,444,445,446,447,448,449,450,451,452,453,454,455,456,457,458,459,460,461,462,463,464,465,466,467,468,469,470,471,472,473,474,475,476,477,478,479,480,481,482,483,484,485,486,487,488,489,490,491,492,493,494,495,496,497,498,499,500,501,502,503,504,505,506,507,508,509,510,511,512,513,514,515,516,517,518,519,520,521,522,523,524,525,526,527,528,529,530,531,532,533,534,535,536,537,538,539,540,541,542,543,544,545,546,547,548,549,550,551,552,553,554,555,556,557,558,559,560,561,562,563,564,565,566,567,568,569,570,571,572,573,574,575,576,577,578,579,580,581,582,583,584,585,586,587,588,589,590,591,592,593,594,595,596,597,598,599);
    acc = acc.rotate_left(3) ^ chain_variants!(compress_variant, seed, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127,128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159,160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175,176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191,192,193,194,195,196,197,198,199,200,201,202,203,204,205,206,207,208,209,210,211,212,213,214,215,216,217,218,219,220,221,222,223,224,225,226,227,228,229,230,231,232,233,234,235,236,237,238,239,240,241,242,243,244,245,246,247,248,249,250,251,252,253,254,255,256,257,258,259,260,261,262,263,264,265,266,267,268,269,270,271,272,273,274,275,276,277,278,279,280,281,282,283,284,285,286,287,288,289,290,291,292,293,294,295,296,297,298,299,300,301,302,303,304,305,306,307,308,309,310,311,312,313,314,315,316,317,318,319,320,321,322,323,324,325,326,327,328,329,330,331,332,333,334,335,336,337,338,339,340,341,342,343,344,345,346,347,348,349,350,351,352,353,354,355,356,357,358,359,360,361,362,363,364,365,366,367,368,369,370,371,372,373,374,375,376,377,378,379,380,381,382,383,384,385,386,387,388,389,390,391,392,393,394,395,396,397,398,399,400,401,402,403,404,405,406,407,408,409,410,411,412,413,414,415,416,417,418,419,420,421,422,423,424,425,426,427,428,429,430,431,432,433,434,435,436,437,438,439,440,441,442,443,444,445,446,447,448,449,450,451,452,453,454,455,456,457,458,459,460,461,462,463,464,465,466,467,468,469,470,471,472,473,474,475,476,477,478,479,480,481,482,483,484,485,486,487,488,489,490,491,492,493,494,495,496,497,498,499,500,501,502,503,504,505,506,507,508,509,510,511,512,513,514,515,516,517,518,519,520,521,522,523,524,525,526,527,528,529,530,531,532,533,534,535,536,537,538,539,540,541,542,543,544,545,546,547,548,549,550,551,552,553,554,555,556,557,558,559,560,561,562,563,564,565,566,567,568,569,570,571,572,573,574,575,576,577,578,579,580,581,582,583,584,585,586,587,588,589,590,591,592,593,594,595,596,597,598,599);
    acc = acc.rotate_left(3) ^ chain_variants!(graph_variant, seed, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127,128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159,160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175,176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191,192,193,194,195,196,197,198,199,200,201,202,203,204,205,206,207,208,209,210,211,212,213,214,215,216,217,218,219,220,221,222,223,224,225,226,227,228,229,230,231,232,233,234,235,236,237,238,239,240,241,242,243,244,245,246,247,248,249,250,251,252,253,254,255,256,257,258,259,260,261,262,263,264,265,266,267,268,269,270,271,272,273,274,275,276,277,278,279,280,281,282,283,284,285,286,287,288,289,290,291,292,293,294,295,296,297,298,299,300,301,302,303,304,305,306,307,308,309,310,311,312,313,314,315,316,317,318,319,320,321,322,323,324,325,326,327,328,329,330,331,332,333,334,335,336,337,338,339,340,341,342,343,344,345,346,347,348,349,350,351,352,353,354,355,356,357,358,359,360,361,362,363,364,365,366,367,368,369,370,371,372,373,374,375,376,377,378,379,380,381,382,383,384,385,386,387,388,389,390,391,392,393,394,395,396,397,398,399,400,401,402,403,404,405,406,407,408,409,410,411,412,413,414,415,416,417,418,419,420,421,422,423,424,425,426,427,428,429,430,431,432,433,434,435,436,437,438,439,440,441,442,443,444,445,446,447,448,449,450,451,452,453,454,455,456,457,458,459,460,461,462,463,464,465,466,467,468,469,470,471,472,473,474,475,476,477,478,479,480,481,482,483,484,485,486,487,488,489,490,491,492,493,494,495,496,497,498,499,500,501,502,503,504,505,506,507,508,509,510,511,512,513,514,515,516,517,518,519,520,521,522,523,524,525,526,527,528,529,530,531,532,533,534,535,536,537,538,539,540,541,542,543,544,545,546,547,548,549,550,551,552,553,554,555,556,557,558,559,560,561,562,563,564,565,566,567,568,569,570,571,572,573,574,575,576,577,578,579,580,581,582,583,584,585,586,587,588,589,590,591,592,593,594,595,596,597,598,599);
    acc = acc.rotate_left(3) ^ chain_variants!(float_variant, seed as u64, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127,128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159,160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175,176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191,192,193,194,195,196,197,198,199,200,201,202,203,204,205,206,207,208,209,210,211,212,213,214,215,216,217,218,219,220,221,222,223,224,225,226,227,228,229,230,231,232,233,234,235,236,237,238,239,240,241,242,243,244,245,246,247,248,249,250,251,252,253,254,255,256,257,258,259,260,261,262,263,264,265,266,267,268,269,270,271,272,273,274,275,276,277,278,279,280,281,282,283,284,285,286,287,288,289,290,291,292,293,294,295,296,297,298,299,300,301,302,303,304,305,306,307,308,309,310,311,312,313,314,315,316,317,318,319,320,321,322,323,324,325,326,327,328,329,330,331,332,333,334,335,336,337,338,339,340,341,342,343,344,345,346,347,348,349,350,351,352,353,354,355,356,357,358,359,360,361,362,363,364,365,366,367,368,369,370,371,372,373,374,375,376,377,378,379,380,381,382,383,384,385,386,387,388,389,390,391,392,393,394,395,396,397,398,399,400,401,402,403,404,405,406,407,408,409,410,411,412,413,414,415,416,417,418,419,420,421,422,423,424,425,426,427,428,429,430,431,432,433,434,435,436,437,438,439,440,441,442,443,444,445,446,447,448,449,450,451,452,453,454,455,456,457,458,459,460,461,462,463,464,465,466,467,468,469,470,471,472,473,474,475,476,477,478,479,480,481,482,483,484,485,486,487,488,489,490,491,492,493,494,495,496,497,498,499,500,501,502,503,504,505,506,507,508,509,510,511,512,513,514,515,516,517,518,519,520,521,522,523,524,525,526,527,528,529,530,531,532,533,534,535,536,537,538,539,540,541,542,543,544,545,546,547,548,549,550,551,552,553,554,555,556,557,558,559,560,561,562,563,564,565,566,567,568,569,570,571,572,573,574,575,576,577,578,579,580,581,582,583,584,585,586,587,588,589,590,591,592,593,594,595,596,597,598,599);
    acc ^= chain_variants!(state_variant, seed, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127,128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159,160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175,176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191,192,193,194,195,196,197,198,199,200,201,202,203,204,205,206,207,208,209,210,211,212,213,214,215,216,217,218,219,220,221,222,223,224,225,226,227,228,229,230,231,232,233,234,235,236,237,238,239,240,241,242,243,244,245,246,247,248,249,250,251,252,253,254,255,256,257,258,259,260,261,262,263,264,265,266,267,268,269,270,271,272,273,274,275,276,277,278,279,280,281,282,283,284,285,286,287,288,289,290,291,292,293,294,295,296,297,298,299,300,301,302,303,304,305,306,307,308,309,310,311,312,313,314,315,316,317,318,319,320,321,322,323,324,325,326,327,328,329,330,331,332,333,334,335,336,337,338,339,340,341,342,343,344,345,346,347,348,349,350,351,352,353,354,355,356,357,358,359,360,361,362,363,364,365,366,367,368,369,370,371,372,373,374,375,376,377,378,379,380,381,382,383,384,385,386,387,388,389,390,391,392,393,394,395,396,397,398,399,400,401,402,403,404,405,406,407,408,409,410,411,412,413,414,415,416,417,418,419,420,421,422,423,424,425,426,427,428,429,430,431,432,433,434,435,436,437,438,439,440,441,442,443,444,445,446,447,448,449,450,451,452,453,454,455,456,457,458,459,460,461,462,463,464,465,466,467,468,469,470,471,472,473,474,475,476,477,478,479,480,481,482,483,484,485,486,487,488,489,490,491,492,493,494,495,496,497,498,499,500,501,502,503,504,505,506,507,508,509,510,511,512,513,514,515,516,517,518,519,520,521,522,523,524,525,526,527,528,529,530,531,532,533,534,535,536,537,538,539,540,541,542,543,544,545,546,547,548,549,550,551,552,553,554,555,556,557,558,559,560,561,562,563,564,565,566,567,568,569,570,571,572,573,574,575,576,577,578,579,580,581,582,583,584,585,586,587,588,589,590,591,592,593,594,595,596,597,598,599) as u64;
    acc = acc.rotate_left(3) ^ chain_variants!(bitpack_variant, seed, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127,128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159,160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175,176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191,192,193,194,195,196,197,198,199,200,201,202,203,204,205,206,207,208,209,210,211,212,213,214,215,216,217,218,219,220,221,222,223,224,225,226,227,228,229,230,231,232,233,234,235,236,237,238,239,240,241,242,243,244,245,246,247,248,249,250,251,252,253,254,255,256,257,258,259,260,261,262,263,264,265,266,267,268,269,270,271,272,273,274,275,276,277,278,279,280,281,282,283,284,285,286,287,288,289,290,291,292,293,294,295,296,297,298,299,300,301,302,303,304,305,306,307,308,309,310,311,312,313,314,315,316,317,318,319,320,321,322,323,324,325,326,327,328,329,330,331,332,333,334,335,336,337,338,339,340,341,342,343,344,345,346,347,348,349,350,351,352,353,354,355,356,357,358,359,360,361,362,363,364,365,366,367,368,369,370,371,372,373,374,375,376,377,378,379,380,381,382,383,384,385,386,387,388,389,390,391,392,393,394,395,396,397,398,399,400,401,402,403,404,405,406,407,408,409,410,411,412,413,414,415,416,417,418,419,420,421,422,423,424,425,426,427,428,429,430,431,432,433,434,435,436,437,438,439,440,441,442,443,444,445,446,447,448,449,450,451,452,453,454,455,456,457,458,459,460,461,462,463,464,465,466,467,468,469,470,471,472,473,474,475,476,477,478,479,480,481,482,483,484,485,486,487,488,489,490,491,492,493,494,495,496,497,498,499,500,501,502,503,504,505,506,507,508,509,510,511,512,513,514,515,516,517,518,519,520,521,522,523,524,525,526,527,528,529,530,531,532,533,534,535,536,537,538,539,540,541,542,543,544,545,546,547,548,549,550,551,552,553,554,555,556,557,558,559,560,561,562,563,564,565,566,567,568,569,570,571,572,573,574,575,576,577,578,579,580,581,582,583,584,585,586,587,588,589,590,591,592,593,594,595,596,597,598,599);
    acc = acc.rotate_left(3) ^ chain_variants!(numtheory_variant, seed, 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65,66,67,68,69,70,71,72,73,74,75,76,77,78,79,80,81,82,83,84,85,86,87,88,89,90,91,92,93,94,95,96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127,128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159,160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175,176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191,192,193,194,195,196,197,198,199,200,201,202,203,204,205,206,207,208,209,210,211,212,213,214,215,216,217,218,219,220,221,222,223,224,225,226,227,228,229,230,231,232,233,234,235,236,237,238,239,240,241,242,243,244,245,246,247,248,249,250,251,252,253,254,255,256,257,258,259,260,261,262,263,264,265,266,267,268,269,270,271,272,273,274,275,276,277,278,279,280,281,282,283,284,285,286,287,288,289,290,291,292,293,294,295,296,297,298,299,300,301,302,303,304,305,306,307,308,309,310,311,312,313,314,315,316,317,318,319,320,321,322,323,324,325,326,327,328,329,330,331,332,333,334,335,336,337,338,339,340,341,342,343,344,345,346,347,348,349,350,351,352,353,354,355,356,357,358,359,360,361,362,363,364,365,366,367,368,369,370,371,372,373,374,375,376,377,378,379,380,381,382,383,384,385,386,387,388,389,390,391,392,393,394,395,396,397,398,399,400,401,402,403,404,405,406,407,408,409,410,411,412,413,414,415,416,417,418,419,420,421,422,423,424,425,426,427,428,429,430,431,432,433,434,435,436,437,438,439,440,441,442,443,444,445,446,447,448,449,450,451,452,453,454,455,456,457,458,459,460,461,462,463,464,465,466,467,468,469,470,471,472,473,474,475,476,477,478,479,480,481,482,483,484,485,486,487,488,489,490,491,492,493,494,495,496,497,498,499,500,501,502,503,504,505,506,507,508,509,510,511,512,513,514,515,516,517,518,519,520,521,522,523,524,525,526,527,528,529,530,531,532,533,534,535,536,537,538,539,540,541,542,543,544,545,546,547,548,549,550,551,552,553,554,555,556,557,558,559,560,561,562,563,564,565,566,567,568,569,570,571,572,573,574,575,576,577,578,579,580,581,582,583,584,585,586,587,588,589,590,591,592,593,594,595,596,597,598,599);
    black_box(acc)
}
