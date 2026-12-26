fn main() {
    println!(
        "a shared reader: {} bytes",
        std::mem::size_of::<areneon_observe_core::public::PublicReader<'static>>()
    );
}
