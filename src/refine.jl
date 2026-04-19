# Precision refinement: retry :unknown regions with higher-precision
# intervals (typically Interval{BigFloat}).
#
# Standard strategy:
#
#   rts = roots(f, X0; contractor = Krawczyk)            # cheap Float64 pass
#   rts = refine_precision(rts, f; precision = 128, ...) # opt-in refine only
#                                                        # :unknown regions
#
# The refinement runs a fresh `roots` call on each :unknown region at
# the requested BigFloat precision, with a per-region wall-clock
# budget to prevent infinite subdivision at a genuine multi-root
# (e.g. `x^2 = y^2 = 0` has mult ≥ 4 — BigFloat doesn't rescue
# Krawczyk's divergent preconditioner, but it will cheerfully
# subdivide forever).

export refine_precision

"""
    refine_precision(rts, f; precision = 128, contractor = Krawczyk,
                              max_iteration_per_region = 10_000, kwargs...)

Return a new `Vector{Root}` where every `:unknown` region in `rts`
is retried at `BigFloat` precision `precision`.  `:unique` regions
are passed through unchanged.

Per-region effort is bounded by `max_iteration_per_region` — BigFloat
subdivision at a true multiplicity-≥-2 root is a bottomless well
(Krawczyk's preconditioner stays divergent at any precision), so
the cap is mandatory rather than advisory.

Other `kwargs` are forwarded to `roots`; `abstol`, `reltol`, and
`where_bisect` default to precision-appropriate values if not
supplied.

Side effect: calls `setprecision(BigFloat, precision)`; the old
precision is restored on return.
"""
function refine_precision(rts::AbstractVector{<:Root}, f;
                          precision::Int = 128,
                          contractor = Krawczyk,
                          max_iteration_per_region::Int = 10_000,
                          abstol = nothing,
                          reltol = nothing,
                          where_bisect = nothing,
                          kwargs...)
    setprecision(BigFloat, precision) do
        _abstol = abstol === nothing ? BigFloat("1e-$(div(precision, 5))") : abstol
        _reltol = reltol === nothing ? BigFloat("0")                        : reltol
        _where  = where_bisect === nothing ? BigFloat("0.49609375")         : where_bisect

        out = Root[]
        for r in rts
            if root_status(r) != :unknown
                push!(out, r); continue
            end
            big_region = _to_bigfloat(root_region(r))
            refined = try
                roots(f, big_region;
                      contractor = contractor,
                      abstol = _abstol, reltol = _reltol,
                      where_bisect = _where,
                      max_iteration = max_iteration_per_region,
                      kwargs...)
            catch
                Root[r]        # leave the original if BigFloat retry errors
            end
            isempty(refined) && continue
            append!(out, refined)
        end
        return out
    end
end

_to_bigfloat(X::Interval{T}) where {T<:AbstractFloat} =
    interval(BigFloat(inf(X)), BigFloat(sup(X)))
_to_bigfloat(X::Interval{BigFloat}) = X
_to_bigfloat(X::AbstractVector{<:Interval}) = _to_bigfloat.(X)
