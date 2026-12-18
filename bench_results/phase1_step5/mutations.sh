#!/bin/bash
# Phase 1 step 5 mutation checks. Each mutation must make a test fail.
cd /c/Users/adame/CJC/.claude/worktrees/dapp-phase1-determinism
S=/c/Users/adame/AppData/Local/Temp/claude/s/155465027669/scratchpad
export CARGO_TARGET_DIR=$(cygpath -w $S/ab/new-target)
P=crates/cjc-repro/src/philox.rs
R=crates/cjc-runtime/src/tensor.rs
mut() { # label file sed-expr test-args
  cp "$2" $S/mut5_backup
  sed -i "$3" "$2"
  if cmp -s "$2" $S/mut5_backup; then echo "$1 -> MUTATION DID NOT APPLY"; return; fi
  echo "$1 -> $(cargo test --release $4 2>&1 | grep -E '^test result' | grep -v ' 0 failed' | head -1 || true)"
  cp $S/mut5_backup "$2"
}
mut "no key bump between rounds" $P 's/            key\[0\] = key\[0\].wrapping_add(W0);/            key[0] = key[0];/' "-p cjc-repro philox"
mut "split shares the data domain" $P 's/^const TAG_SPLIT: u32 = 1;/const TAG_SPLIT: u32 = 0;/' "-p cjc-repro philox"
mut "fill ignores start offset" $P 's/\*x = self.uniform_at(start + i as u64);/*x = self.uniform_at(i as u64);/' "--test philox_keys"
mut "normal takes sin for even" $P 's/if index \& 1 == 0 { r \* c } else { r \* s }/if index \& 1 == 0 { r * s } else { r * c }/' "--test philox_keys"
mut "uniform 52-bit mapping" $P 's/(self.word(index) >> 11) as f64/(self.word(index) >> 12) as f64 * 2.0/' "--test philox_keys"
mut "library mul_add" $R '0,/^pub fn checked_index/s//pub fn __mut_fma(a: f64, b: f64, c: f64) -> f64 { a.mul_add(b, c) }\npub fn checked_index/' "--test determinism_source_guards"
mut "library f64 exp" $R '0,/^pub fn checked_index/s//pub fn __mut_exp(a: f64) -> f64 { a.exp() }\npub fn checked_index/' "--test determinism_source_guards"
