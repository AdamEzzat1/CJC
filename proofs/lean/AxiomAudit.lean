-- Axiom audit for CJCProofs (DAPP Phase 1 step 7). Run: lake env lean AxiomAudit.lean
-- Allowed: none, propext, Quot.sound. Classical.choice and sorryAx are failures.
import CJCProofs
#print axioms CJC.Determinism.splitPoint_bounds
#print axioms CJC.Determinism.splitPoint_pow2
#print axioms CJC.Determinism.tree_congr
#print axioms CJC.Determinism.tree_none_of_empty
#print axioms CJC.Determinism.foldl_finish_keep
#print axioms CJC.Determinism.foldl_finish_untouched
#print axioms CJC.Determinism.runSchedule_mem
#print axioms CJC.Determinism.runSchedule_missing
#print axioms CJC.Determinism.slots_disjoint
#print axioms CJC.Determinism.incomplete_schedule_detected
#print axioms CJC.Determinism.completion_order_fold_not_independent
-- #print axioms CJC.Determinism.scheduler_independent  -- enable once the learning gate states it
