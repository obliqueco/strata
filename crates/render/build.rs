#[path = "src/compiler.rs"]
mod compiler;

fn main() {
    compiler::compile("src/standard");
}
