#[cfg(feature = "adsorption")]
pub mod adsorption;
pub mod analysis;
#[cfg(feature = "build")]
pub mod build;
pub mod calculators;
pub mod core;
pub mod electronic;
pub mod error;
pub mod forcefield;
#[cfg(feature = "globalopt")]
pub mod globalopt;
pub mod gpu;
pub mod io;
#[cfg(feature = "md")]
pub mod md;
#[cfg(feature = "neb")]
pub mod neb;
pub mod optimize;
pub mod phonon;
pub mod symmetry;
pub mod util;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub fn version() -> &'static str {
    VERSION
}

pub use calculators::*;
pub use core::*;
pub use error::*;
pub use forcefield::*;
pub use io::parameters::*;


#[cfg(test)]
#[path = "lib_tests.rs"]
mod tests;
