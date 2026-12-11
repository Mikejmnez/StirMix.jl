module StirMix

# Write your package code here.
using ProgressMeter
using FFTW
using HillFunctions
using JLD2
using LinearAlgebra
using Random: RandomDevice

include("types.jl")
include("domain.jl")
include("spectral_io.jl")
include("spectral.jl")
include("evolution.jl")
include("flow.jl")
include("reconstruction.jl")
include("diagnostics.jl")

export domain,
       renewing_flows,
       rot_domain,
       compute_basis,
       load_basis,
       evolve,
       moments

end
