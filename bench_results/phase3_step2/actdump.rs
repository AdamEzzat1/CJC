// x, then new and old slopes of sigmoid and tanh, as f64 bits in hex.
use cjc_ad::rules::Elementwise;
use cjc_repro::dmath::DetMath;
fn main() {
    let mut xs: Vec<f64> = vec![0.0, -0.0, 1e-300, 5e-324, 1e-10, -1e-10, 1e-5, 0.5, 1.0, 19.0, 20.0, 37.0, 40.0, 100.0, 354.0, 372.0, 700.0, 709.0, 710.0, 745.0, 800.0, 1e300];
    let n = xs.len();
    for i in 0..n { let v = -xs[i]; xs.push(v); }
    // A log-spaced sweep over 1e-8 .. 800 with both signs, plus a dense linear sweep in [-40, 40].
    for k in 0..4000 { let x = 10f64.powf(-8.0 + 10.9 * k as f64 / 4000.0); xs.push(x); xs.push(-x); }
    for k in 0..4001 { xs.push(-40.0 + 80.0 * k as f64 / 4000.0); }
    for x in xs {
        let ys = Elementwise::Sigmoid.fwd(x);
        let yt = Elementwise::Tanh.fwd(x);
        let ns = Elementwise::Sigmoid.pullback(x, ys, 1.0);
        let nt = Elementwise::Tanh.pullback(x, yt, 1.0);
        let os = ys * (1.0 - ys);
        let ot = 1.0 - yt * yt;
        println!("{:016x} {:016x} {:016x} {:016x} {:016x}", x.to_bits(), ns.to_bits(), os.to_bits(), nt.to_bits(), ot.to_bits());
        let _ = x.det_exp();
    }
}
