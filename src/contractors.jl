function image_contains_zero(f, R::Root)
    X = root_region(R)
    R.status == :empty && return Root(X, :empty)

    imX = f(X)
    size(imX) != size(X) && throw(DimensionMismatch("input and output dimensions of f must be the same"))

    if !(all(in_interval.(0, imX))) || isempty_region(imX)
        return Root(X, :empty)
    end

    return Root(X, :unknown)
end

"""
    AbstractContractor

Abstract type for contractors.
"""
abstract type AbstractContractor end

struct Bisection <: AbstractContractor end
struct Newton <: AbstractContractor end
struct Krawczyk <: AbstractContractor end

function contract(::Type{Newton}, f, derivative, X::Interval)
    m = interval(mid(X))
    return m - (f(m) / derivative(X))
end

function contract(::Type{Newton}, f, derivative, X::AbstractVector)
    m = interval.(mid.(X))
    J = derivative(X)
    y = gauss_elimination_interval(J, f(m))  # J \ f(m)
    return m .- y
end

function contract(::Type{Krawczyk}, f, derivative, X::Interval)
    m = interval(mid(X))
    Y = inv(derivative(m))

    return m - Y*f(m) + (interval(1) - Y*derivative(X)) * (X - m)
end

function contract(::Type{Krawczyk}, f, derivative, X::AbstractVector)
    # We check the interval derivative first because if it works, we know that
    # the derivative of the center below works as well
    J = derivative(X)
    any(xx -> decoration(xx) == trv, J) && return interval(-Inf, Inf, trv)

    m = mid.(X)
    dm = derivative(m)
    det(dm) == 0 && return interval(-Inf, Inf, trv)

    Y = interval.(inv(dm))
    mm = interval.(m)

    return mm - Y*f(mm) + (interval(I) - Y*J) * (X - mm)
end

function contract(::Type{C}, f::F, derivative::Fp, R::Root) where {C <: AbstractContractor, F, Fp}
    # We first check with the simple bisection method
    # If we can prove it is empty at this point, we don't go further
    R2 = image_contains_zero(f, R)
    C == Bisection && return R2
    R2.status == :empty && return R2

    X = root_region(R)
    contracted_X = contract(C, f, derivative, X)
    istrivial(contracted_X) && return Root(X, :unknown)

    # Only happens if X is partially out of the domain of f
    isempty_region(contracted_X) && return Root(X, :unknown)  # force bisection

    NX = intersect_region(contracted_X, X)

    !isbounded_region(X) && return Root(NX, :unknown)  # force bisection
    isempty_region(NX) && return Root(X, :empty)

    if R.status == :unique || NX ⪽ X  # isstrictsubset_interval, we know there's a unique root inside
        return Root(NX, :unique)
    end

    # ε-inflation fallback (Rump 1980 / Kearfott 1996).  On a box
    # converged to near machine precision the strict-inclusion test
    # cannot pass — the inner and outer endpoints of the contractor
    # image differ by at most an ulp.  Widening X by a small ε and
    # re-running the contractor often succeeds; if K(X_ε) ⊂ int(X_ε)
    # then any root of f in X_ε (which contains X) is unique, and
    # the contractor image on X_ε intersected back with X gives a
    # tight enclosure of that root if it lies in X.
    if !istrivial(NX) && _is_near_precision(NX, X)
        for ε in (1e-3, 1e-2, 1e-1)
            Xε = _inflate(X, ε)
            Cε = contract(C, f, derivative, Xε)
            (istrivial(Cε) || isempty_region(Cε)) && continue
            NXε = intersect_region(Cε, Xε)
            if NXε ⪽ Xε
                # Unique root in Xε; tighten back into X if possible.
                tight = intersect_region(NXε, X)
                isempty_region(tight) && continue
                return Root(tight, :unique)
            end
        end
    end

    return Root(NX, :unknown)
end

# Box has been contracted but not strictly inside X.  Either the
# contractor is genuinely stuck (root multiplicity, singular Jacobian)
# or X has bisected down to where strict inclusion can't pass for
# numerical reasons.  We try ε-inflation in the latter case only.
function _is_near_precision(NX::Interval, X::Interval)
    d = diam(X)
    return d < 1e-8 || d < 16 * eps(max(abs(inf(X)), abs(sup(X))))
end
function _is_near_precision(NX::AbstractVector{<:Interval}, X::AbstractVector{<:Interval})
    return any(i -> _is_near_precision(NX[i], X[i]), eachindex(X))
end

_inflate(X::Interval, ε) = let m = mid(X), r = radius(X), pad = max(r * (1 + ε), r + 1e-12)
    interval(m - pad, m + pad)
end
_inflate(X::AbstractVector{<:Interval}, ε) = _inflate.(X, ε)

function contract(root_problem::RootProblem{C}, R::Root) where C
    return contract(C, root_problem.f, root_problem.derivative, R)
end

"""
    refine(root_problem::RootProblem, X::Root)

Refine a root.
"""
function refine(root_problem::RootProblem{C}, R::Root) where C
    root_status(R) != :unique && throw(ArgumentError("trying to refine a non unique root"))

    X = root_region(R)

    while diam_region(X) > root_problem.abstol
        contracted = contract(C, root_problem.f, root_problem.derivative, X)
        istrivial(contracted) && break  # no point going further
        NX = intersect_region(contracted, X)
        isequal_region(NX, X) && break  # reached limit of precision
        X = NX
    end

    return Root(X, :unique, :converged)
end