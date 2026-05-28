//! The entrypoint for testing binaries
use cando2::{CandoError, runners::bin_runner::conduct_bin};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let raw_args: Vec<&str> = args.iter().map(|e| &**e).collect();

    match conduct_bin(&raw_args) {
        Ok(res) => {
            if res.any_vector_failed {
                CandoError::AnyVectorFailed.exit()
            }
        }
        Err(e) => e.exit(),
    }
}
