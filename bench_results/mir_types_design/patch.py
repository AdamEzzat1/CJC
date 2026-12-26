import sys,re
p=sys.argv[1]+"/crates/cjc-mir-exec/src/lib.rs"; s=open(p,encoding="utf8").read()
def r(a,b,n=1):
    global s
    assert s.count(a)==n,(s.count(a),a); s=s.replace(a,b)
r("mod regexec;","mod regexec;\npub mod ty;")
r("    pub fn eval_expr(&mut self, expr: &MirExpr) -> MirExecResult {","""    pub fn eval_expr(&mut self, expr: &MirExpr) -> MirExecResult {
        if ty::mode() != 1 { return self.eval_expr0(expr); }
        let r = self.eval_expr0(expr)?; ty::check(expr, &r); Ok(r)
    }
    fn eval_expr0(&mut self, expr: &MirExpr) -> MirExecResult {""")
r("    fn eval_binary(&mut self, op: BinOp, left: &MirExpr, right: &MirExpr) -> MirExecResult {","""    fn eval_binary(&mut self, op: BinOp, left: &MirExpr, right: &MirExpr) -> MirExecResult {
        if ty::mode() == 1 { ty::LAST.with(|l| l.borrow_mut().push((left as *const _ as usize, right as *const _ as usize, ty::K::Top, ty::K::Top)));
            let r = self.eval_binary0(op, left, right);
            let (_, _, a, b) = ty::LAST.with(|l| l.borrow_mut().pop().unwrap()); ty::op(left, right, a, b); return r; }
        self.eval_binary0(op, left, right)
    }
    fn eval_binary0(&mut self, op: BinOp, left: &MirExpr, right: &MirExpr) -> MirExecResult {""")
r("    fn dispatch_builtin_call(&mut self, name: &str, args: Vec<Value>) -> MirExecResult {","""    fn dispatch_builtin_call(&mut self, name: &str, args: Vec<Value>) -> MirExecResult {
        let m = ty::mode(); if m == 0 { return self.dispatch_builtin_call0(name, args); }
        let k: Vec<ty::K> = args.iter().map(ty::K::of).collect();
        let t = ty::tin(); let r = self.dispatch_builtin_call0(name, args); ty::tout(t);
        if m == 1 { if let Ok(v) = &r { ty::seen(name, &k, v) } } r
    }
    fn dispatch_builtin_call0(&mut self, name: &str, args: Vec<Value>) -> MirExecResult {""")
r("""    fn dispatch_method(
        &mut self,
        receiver: Value,
        method: &str,
        args: Vec<Value>,
    ) -> MirExecResult {""","""    fn dispatch_method(&mut self, receiver: Value, method: &str, args: Vec<Value>) -> MirExecResult {
        let m = ty::mode(); if m == 0 { return self.dispatch_method0(receiver, method, args); }
        let mut k = vec![ty::K::of(&receiver)]; k.extend(args.iter().map(ty::K::of));
        let t = ty::tin(); let r = self.dispatch_method0(receiver, method, args); ty::tout(t);
        if m == 1 { if let Ok(v) = &r { ty::seen(&format!(".{method}"), &k, v) } } r
    }
    fn dispatch_method0(
        &mut self,
        receiver: Value,
        method: &str,
        args: Vec<Value>,
    ) -> MirExecResult {""")
r("            let result = match self.exec_body_in(&func.body, true) {","            let m1 = ty::mode() == 1; if m1 { ty::enter(&current_name, &current_args); }\n            let result0 = self.exec_body_in(&func.body, true); if m1 { ty::leave(); }\n            let result = match result0 {")
r("        // Execute __main\n","        ty::prepare(&self.functions, &self.register_code.index.keys().cloned().collect());\n        // Execute __main\n")
r("        let result =\n            regexec::run(","        let t0 = ty::mode() == 2 && self.call_depth < 1_000_000; let t0 = if t0 { Some(std::time::Instant::now()) } else { None };\n        let result =\n            regexec::run(")
r("        Some(result.map(|bits| regexec::decode","        if let Some(t) = t0 { ty::treg(t); }\n        Some(result.map(|bits| regexec::decode")
open(p,"w",encoding="utf8").write(s)
# record operand kinds: check() sees each operand value
p=sys.argv[1]+"/crates/cjc-mir-exec/src/ty.rs"; s=open(p,encoding="utf8").read()
s=s.replace("pub fn check(e: &MirExpr, v: &Value) {","""thread_local!(pub static LAST: RefCell<Vec<(usize, usize, K, K)>> = RefCell::new(vec![]));
pub fn tin() -> Option<std::time::Instant> { S.with(|s| { let mut s = s.borrow_mut(); s.depth += 1; (s.depth == 1).then(std::time::Instant::now) }) }
pub fn tout(t: Option<std::time::Instant>) { S.with(|s| { let mut s = s.borrow_mut(); s.depth -= 1; if let Some(t) = t { s.t_builtin += t.elapsed().as_nanos() as u64 } }) }
pub fn treg(t: std::time::Instant) { S.with(|s| { let mut s = s.borrow_mut(); if s.depth == 0 { s.t_reg += t.elapsed().as_nanos() as u64 } }) }
pub fn check(e: &MirExpr, v: &Value) {
    LAST.with(|l| if let Some(x) = l.borrow_mut().last_mut() { if x.0 == at(e) { x.2 = K::of(v) } if x.1 == at(e) { x.3 = K::of(v) } });""")
open(p,"w",encoding="utf8").write(s)
