use std::sync::OnceLock;

use regex::Regex;

pub mod tokenize;
pub mod train;
static SPLIT_REGEX: OnceLock<Regex> = OnceLock::new();