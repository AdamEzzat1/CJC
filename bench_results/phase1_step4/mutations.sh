#!/bin/bash
# Each mutation: back up file, apply sed, run named test file, restore.
S=/c/Users/adame/AppData/Local/Temp/claude/s/155465027669/scratchpad
export CARGO_TARGET_DIR=$(cygpath -w $S/ab/new-target)
run() { # name file sed-expr test
  cp "$2" "$S/mut_backup"
  sed -i "$3" "$2"
  if cmp -s "$2" "$S/mut_backup"; then echo "$1: SED DID NOT APPLY"; return; fi
  r=$(cargo test --release --test "$4" 2>&1 | grep -E "test result|^error\[" | head -2)
  cp "$S/mut_backup" "$2"
  echo "$1 -> $r"
}
run "M1 CSE no invalidation" crates/cjc-mir/src/optimize.rs 's/        if !fx.is_empty() {$/        if false \&\& !fx.is_empty() {/' mir_opt_miscompile
run "M2 LICM place_root ignores fields" crates/cjc-mir/src/optimize.rs 's/        | MirExprKind::MultiIndex { object, .. } => place_root(object),/        | MirExprKind::MultiIndex { .. } => None,/' mir_opt_miscompile
run "M3 unroll flat splice" crates/cjc-mir/src/optimize.rs 's/kind: MirExprKind::Block(MirBody { stmts: body.stmts.clone(), result: None }),/kind: MirExprKind::Block(MirBody { stmts: vec![], result: None }),/' mir_opt_miscompile
run "B1-3 rowwise whole tensor" crates/cjc-ad/src/lib.rs 's/            Some(inner) => (len \/ inner, inner),/            Some(_) => (1, len),/' batch_invariance
run "D4 accept fractional index" crates/cjc-runtime/src/tensor.rs 's/    if !(v.is_finite() \&\& v >= 0.0 \&\& v.fract() == 0.0) {/    if !(v.is_finite() \&\& v >= 0.0) {/' batch_invariance
run "softmax untrimmed buffer" crates/cjc-runtime/src/tensor.rs 's/            &data_ref\[..self.len()\]/            \&data_ref/' batch_invariance
run "gather axis falls back to flat" crates/cjc-ad/src/lib.rs 's/    let inner: usize = shape\[axis + 1..\].iter().product();/    let inner: usize = 1;/' batch_invariance
