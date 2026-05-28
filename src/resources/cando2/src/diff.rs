use diffy::{self, DiffOptions, PatchFormatter};

/// Wrapper around diffy to format diffs.
/// Creates a colored diff using expected and got rather
/// than original and modified
pub fn get_diff(expected: &str, got: &str) -> String {
    let patch = DiffOptions::new()
        .set_original_filename("expected")
        .set_modified_filename("got")
        .create_patch(expected, got);
    let f = PatchFormatter::new().with_color();
    format!("{}", f.fmt_patch(&patch))
}
