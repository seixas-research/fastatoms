use thiserror::Error;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum FastAtomsError {
    #[error("{0}")]
    InputError(String),
    #[error("{0}")]
    CalculatorError(String),
    #[error("{0}")]
    PropertyNotImplementedError(String),
    #[error("{0}")]
    MLIPError(String),
    #[error("{0}")]
    ForcefieldError(String),
    #[error("{0}")]
    ExtxyzError(String),
    #[error("{0}")]
    OptimizerError(String),
    #[error("{0}")]
    DynamicsError(String),
    #[error("{0}")]
    PhononError(String),
    #[error("{0}")]
    NEBError(String),
    #[error("{0}")]
    ConstraintError(String),
    #[error("{0}")]
    BuildError(String),
    #[error("{0}")]
    SymmetryError(String),
    #[error("{0}")]
    AnalysisError(String),
    #[error("{0}")]
    ElectronicError(String),
    #[error("{0}")]
    AdsorptionError(String),
    #[error("{0}")]
    GlobalOptimizationError(String),
    #[error("{0}")]
    InvalidArgument(String),
    #[error("{0}")]
    OutOfRange(String),
    #[error("{0}")]
    Runtime(String),
}

pub type Result<T> = std::result::Result<T, FastAtomsError>;

impl FastAtomsError {
    pub fn input(msg: impl Into<String>) -> Self {
        Self::InputError(msg.into())
    }

    pub fn calculator(msg: impl Into<String>) -> Self {
        Self::CalculatorError(msg.into())
    }

    pub fn property_not_implemented(msg: impl Into<String>) -> Self {
        Self::PropertyNotImplementedError(msg.into())
    }

    pub fn mlip(msg: impl Into<String>) -> Self {
        Self::MLIPError(msg.into())
    }

    pub fn forcefield(msg: impl Into<String>) -> Self {
        Self::ForcefieldError(msg.into())
    }

    pub fn extxyz(msg: impl Into<String>) -> Self {
        Self::ExtxyzError(msg.into())
    }

    pub fn optimizer(msg: impl Into<String>) -> Self {
        Self::OptimizerError(msg.into())
    }

    pub fn dynamics(msg: impl Into<String>) -> Self {
        Self::DynamicsError(msg.into())
    }

    pub fn phonon(msg: impl Into<String>) -> Self {
        Self::PhononError(msg.into())
    }

    pub fn neb(msg: impl Into<String>) -> Self {
        Self::NEBError(msg.into())
    }

    pub fn constraint(msg: impl Into<String>) -> Self {
        Self::ConstraintError(msg.into())
    }

    pub fn build(msg: impl Into<String>) -> Self {
        Self::BuildError(msg.into())
    }

    pub fn symmetry(msg: impl Into<String>) -> Self {
        Self::SymmetryError(msg.into())
    }

    pub fn analysis(msg: impl Into<String>) -> Self {
        Self::AnalysisError(msg.into())
    }

    pub fn electronic(msg: impl Into<String>) -> Self {
        Self::ElectronicError(msg.into())
    }

    pub fn adsorption(msg: impl Into<String>) -> Self {
        Self::AdsorptionError(msg.into())
    }

    pub fn global_optimization(msg: impl Into<String>) -> Self {
        Self::GlobalOptimizationError(msg.into())
    }

    pub fn invalid_argument(msg: impl Into<String>) -> Self {
        Self::InvalidArgument(msg.into())
    }

    pub fn out_of_range(msg: impl Into<String>) -> Self {
        Self::OutOfRange(msg.into())
    }

    pub fn runtime(msg: impl Into<String>) -> Self {
        Self::Runtime(msg.into())
    }

    pub fn message(&self) -> &str {
        match self {
            Self::InputError(m)
            | Self::CalculatorError(m)
            | Self::PropertyNotImplementedError(m)
            | Self::MLIPError(m)
            | Self::ForcefieldError(m)
            | Self::ExtxyzError(m)
            | Self::OptimizerError(m)
            | Self::DynamicsError(m)
            | Self::PhononError(m)
            | Self::NEBError(m)
            | Self::ConstraintError(m)
            | Self::BuildError(m)
            | Self::SymmetryError(m)
            | Self::AnalysisError(m)
            | Self::ElectronicError(m)
            | Self::AdsorptionError(m)
            | Self::GlobalOptimizationError(m)
            | Self::InvalidArgument(m)
            | Self::OutOfRange(m)
            | Self::Runtime(m) => m,
        }
    }
}

impl From<std::io::Error> for FastAtomsError {
    fn from(err: std::io::Error) -> Self {
        Self::Runtime(err.to_string())
    }
}
