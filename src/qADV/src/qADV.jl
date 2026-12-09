module qADV

# qADV — Julia package for the oracle-query simulations in
# "On the Quantum Advantage in Black-Box Adversarial Attacks":
# Sparse-RS, Vanilla Grover with quantum counting, and BBHT / GAS-BBHT.
#
# Quantum-search primitives (closed-form and state-vector Grover, GAS with the
# BBHT schedule, quantum counting, Pauli noise) live in `quantum_core/`; the
# three samplers live in `samplers/`.

using Random

include("quantum_core/Measurement.jl")
include("quantum_core/QuantumCounting.jl")
include("quantum_core/GroverAnalytic.jl")
include("quantum_core/GroverEvolution.jl")
include("quantum_core/GroverAdaptiveSearch.jl")
include("quantum_core/PauliNoise.jl")

include("samplers/sparse_rs_sampler.jl")
include("samplers/vanilla_grover_sampler.jl")
include("samplers/gas_bbht_sampler.jl")

export SparseRSSampler, sparse_rs_p_schedule, propose
export VanillaGroverSampler
export GASBBHTSampler

export PauliNoiseChannel, pauli_noise_symmetric
export apply_noise!, noisy_grover_search, noisy_step_gas!

export GroverAnalytic, GroverAnalytic_with_counting
export sample_grover, p_match
export GroverEvolution, grover_iterate!, grover_search

export BBHTSchedule, GroverAdaptiveSearch, step_gas!

export QuantumCountingPE, quantum_counting_attempt
export gao_default_p, adaptive_counting_p, counting_oracle_cost

export sample

end # module qADV
