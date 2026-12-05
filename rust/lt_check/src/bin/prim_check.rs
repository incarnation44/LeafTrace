//! Usage: prim_check <primitives.bin> [--json out.json]
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let blob = std::fs::read(&a[1]).expect("read blob");
    let (report, fails) = lt_core::selfcheck::run_primitives(&blob);
    print!("{report}");
    if a.len() > 3 && a[2] == "--json" {
        std::fs::write(&a[3], &report).unwrap();
    }
    std::process::exit(if fails == 0 { 0 } else { 1 });
}
