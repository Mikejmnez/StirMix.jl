# API

## Domains

```@docs
domain
rot_domain
```

## Spectral bases

```@docs
compute_basis
load_basis
```

## Solvers

```@docs
evolve
evolve(::StirMix.Domain, ::StirMix.SpectralBasis, ::Vector{<:Number}, ::Vector{<:Number}, ::Any)
evolve(::StirMix.Domain, ::StirMix.SpectralBasis, ::Matrix{Float64}, ::Any)
evolve(::StirMix.Domain, ::StirMix.BasesIter, ::Matrix{Float64}, ::Any)
evolve(::StirMix.Domain, ::StirMix.BasesIter, ::Vector{Float64}, ::Vector{<:Number}, ::Any)
evolve(::StirMix.RotatedDomain, ::StirMix.SpectralBasis, ::Matrix{Float64}, ::Any)
evolve(::StirMix.RotatedDomain, ::StirMix.SpectralBasis, ::Union{Vector{Float64}, Vector{ComplexF64}}, ::Vector{<:Number}, ::Any)
renewing_flows
```

## Diagnostics

```@docs
moments
```

## Types

```@docs
StirMix.Domain
StirMix.RotatedDomain
StirMix.SpectralBasis
StirMix.SavedBasis
StirMix.BasesIter
```
