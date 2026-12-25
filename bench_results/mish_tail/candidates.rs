use cjc_repro::dmath::DetMath; use std::io::{self,BufRead}; use std::hint::black_box; use std::time::Instant;
fn old(x:f64)->f64{ x*(1.0+x.det_exp()).det_ln().det_tanh() }
fn log1p(x:f64)->f64{ x*x.det_exp().det_ln_1p().det_tanh() }
// tanh(ln u) = (u^2-1)/(u^2+1), u = 1+e
fn alg(x:f64)->f64{ if x<=0.0 { let e=x.det_exp(); let t=e*(2.0+e); x*(t/(2.0+t)) } else { let s=(-x).det_exp(); let d=1.0+2.0*s; x*(d/(d+2.0*s*s)) } }
// 1 - 2/(..) free variant for x>0
fn alg2(x:f64)->f64{ if x<=0.0 { let e=x.det_exp(); let t=e*(2.0+e); x*t/(2.0+t) } else { let s=(-x).det_exp(); let d=1.0+2.0*s; x*d/(d+2.0*s*s) } }
const F:[fn(f64)->f64;4]=[old,log1p,alg,alg2];
fn main(){
 if std::env::args().nth(1).as_deref()==Some("time"){ let xs:Vec<f64>=(0..10000).map(|i| -20.0+i as f64*0.004).collect();
  for r in 0..7{ for k in 0..4{ let k=(k+r)%4; let t=Instant::now(); for _ in 0..50{ for &x in &xs{ black_box(F[k](black_box(x))); } } println!("{} {:.1}",["old","log1p","alg","alg2"][k],t.elapsed().as_secs_f64()/500000.0*1e9);} } return;}
 for l in io::stdin().lock().lines(){ let x=f64::from_bits(u64::from_str_radix(l.unwrap().trim(),16).unwrap()); println!("{}",F.map(|f| format!("{:016x}",f(x).to_bits())).join(" ")); } }
