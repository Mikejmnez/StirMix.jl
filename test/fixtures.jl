# Shared test fixtures, in the spirit of pytest's conftest.py.
#
# `fixture(:name)` builds the named object the first time a testset asks for it and
# returns the cached object after that. A fixture exists only for setup that at least
# two testsets build identically and use (setup that a testset is testing stays in
# that testset). Fixtures are shared, so a testset must not mutate one; a testset
# that needs a basis of its own builds it locally.
#
# Fetch fixtures with `fixture(...)`, not through a variable of the outer testset:
# an assignment in a nested @testset overwrites the outer variable for every later
# testset.

const _FIXTURES = Dict{Symbol, Function}()
const _FIXTURE_CACHE = Dict{Symbol, Any}()

function fixture(name::Symbol)
    haskey(_FIXTURE_CACHE, name) && return _FIXTURE_CACHE[name]
    value = _FIXTURES[name]()
    _FIXTURE_CACHE[name] = value
    return value
end

# --- small default domain -----------------------------------------------------------
# aspect ratio 1/2: x period π
_FIXTURES[:dom] = () -> domain(0.5, 1, 8, 50)
# :cos at Pe = 1 on :dom, 10 modes, default options (float64, no odd modes)
_FIXTURES[:cos] = () -> compute_basis(:cos, 1.0, fixture(:dom), 10;
    show_progress = false)

# --- square box (renewing flows, flow shift): N = 16, Pe = 10, Ns = 40 --------------
_FIXTURES[:square_rd] = () -> rot_domain(1, 16, 16)
# L = 2 on the same N; only for argument guards
_FIXTURES[:square_rd2] = () -> rot_domain(2, 32, 16)
_FIXTURES[:square_cos] = () -> compute_basis(:cos, 10.0, fixture(:square_rd).phys, 40;
    show_progress = false, compute_odd = true)
_FIXTURES[:square_cos_rot] = () -> compute_basis(:cos, 10.0, fixture(:square_rd), 40;
    show_progress = false, compute_odd = true)

# --- long box (y-averaged vs 2-D solve, moments along x): Lx = 400π, Pe = 100, Ns = 60
_FIXTURES[:long_dom] = () -> domain(200, 1, 512, 128)
_FIXTURES[:long_cos] = () -> compute_basis(:cos, 100, fixture(:long_dom), 60;
    show_progress = false, compute_odd = true)

# --- even-extension flow (aspect ratio, moments): :linear, Pe = 10, Ns = 40 ---------
_FIXTURES[:ext_dom] = () -> domain(4, 1, 64, 32)
_FIXTURES[:ext_linear] = () -> compute_basis(:linear, 10, fixture(:ext_dom), 40;
    show_progress = false, compute_odd = true)
# Gaussian in y centred at π/2, next to the wall at y = 0
_FIXTURES[:ext_g] = () -> @. exp(-((fixture(:ext_dom).y - π / 2)^2) / 0.2)

# --- y-averaged time-varying solves: wide domain, Pe = 100, Ns = 100 ----------------
_FIXTURES[:avg_dom] = () -> domain(200, 1, 2500, 250)
# centred Gaussian in y, σ² = 1/10
_FIXTURES[:avg_g] = () -> begin
    σ2_y0 = 1 / 10
    y = fixture(:avg_dom).y
    @. exp(-(((y - pi) / (2sqrt(2 * σ2_y0))) .^ 2))
end
_FIXTURES[:avg_tvals] = () -> range(0, 0.2, length = 10)
_FIXTURES[:avg_ft] = () -> sin.(5π .* fixture(:avg_tvals))
# same-Pe :cos bases over the levels of :avg_ft (nt = 0)
_FIXTURES[:avg_cos_bases] = () -> identical_bases_iter(:cos, fixture(:avg_dom), 100,
    fixture(:avg_ft), 100; nt = 0)
