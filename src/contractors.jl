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

"""
    BoxNarrow <: AbstractContractor

Box-consistency contractor (Van Hentenryck–McAllester–Kapur 1997).
For each `(constraint i, variable j)` pair, restricts `f_i` to a 1-D
function of `x_j` (with the other coordinates held at their current
intervals) and runs interval Newton on it to contract `X[j]`.

Strictly tighter than Krawczyk on non-linear expressions where
variables appear multiple times — the standard "dependency problem"
case where `Krawczyk`'s mean-value image is loose because `F'(X)`
is a product of wide intervals.

Typical pattern: `BoxNarrow` first to tighten `X` into the
linearisation regime, then `Krawczyk`/`HansenSengupta` for the
existence/uniqueness certificate.

Cost: `O(n²)` per sweep × ~10 inner Newton steps per pair.
Worthwhile when the Krawczyk preconditioner is too loose
(`max(diam.(X)) > 1`) but the box is narrow enough that the 1-D
Newton's derivative interval doesn't contain zero.

References
----------
Van Hentenryck, P., McAllester, D., Kapur, D. (1997).
*Solving polynomial systems using a branch and prune approach*.
SIAM J. Numer. Anal. 34, 797–827.
Benhamou, F., Goualard, F., Granvilliers, L., Puget, J.-F. (1999).
*Revising hull and box consistency*. ICLP.
"""
struct BoxNarrow <: AbstractContractor end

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

# In 1-D BoxNarrow degenerates to Newton.
contract(::Type{BoxNarrow}, f, derivative, X::Interval) =
    contract(Newton, f, derivative, X)

"""
    box_narrow_coord(f, X, dg, i, j; maxit, tol)

Single-pair iteration: contract `X[j]` using the 1-D restriction of
`f_i` to `x_j` with other coordinates held at `X`.  `dg` is a
precomputed enclosure of `∂f_i/∂x_j` over `X` (typically `J[i, j]`
from the user-provided full Jacobian).  Internal helper for
`contract(::Type{BoxNarrow}, ...)`.
"""
function box_narrow_coord(f, X::AbstractVector{<:Interval}, dg, i::Int, j::Int;
                          maxit::Int = 12, tol::Float64 = 1e-12)
    Y = X[j]
    in_interval(0.0, dg) && return Y      # 1-D Newton can't safely invert
    prev = diam(Y)
    for _ in 1:maxit
        c  = mid(Y); ci = interval(c)
        xs = [k == j ? ci : X[k] for k in eachindex(X)]
        gc = f(xs)[i]
        N  = ci - gc / dg
        Ynew = intersect_interval(Y, N)
        isempty_interval(Ynew) && return Ynew
        w = diam(Ynew)
        (w < tol || w > 0.5 * prev) && (Y = Ynew; break)
        Y = Ynew; prev = w
    end
    return Y
end

function contract(::Type{BoxNarrow}, f, derivative, X::AbstractVector)
    # Phase 1: BoxNarrow sweeps over all (constraint, variable) pairs.
    # Skipped on already-narrow boxes, where converging the 1-D Newton
    # to a width-0 point would defeat the outer strict-inclusion test
    # for uniqueness (Krawczyk needs slack between K(X) and X).
    #
    # Type-preserving update via `_bn_update` so SVector inputs come
    # back out as SVectors (BranchAndPrune's tree types are static).
    Xw = X isa StaticArray ? X : copy(X)
    if maximum(diam.(Xw)) > 1e-3
        n = length(X)
        for _ in 1:2
            J = derivative(Xw)            # cache once per sweep
            any(xx -> decoration(xx) == trv, J) && break
            any_shrink = false
            for i in 1:n, j in 1:n
                Ynew = box_narrow_coord(f, Xw, J[i, j], i, j)
                if isempty_interval(Ynew)
                    return _bn_update(Xw, Ynew, j)
                end
                diam(Ynew) < 0.9 * diam(Xw[j]) && (any_shrink = true)
                Xw = _bn_update(Xw, Ynew, j)
            end
            any_shrink || break
        end
    end
    # Phase 2: hand off to Krawczyk on the contracted box so the outer
    # framework's strict-inclusion test for uniqueness applies to a
    # bona-fide Newton-type image.  A strict-subset return from box
    # consistency alone does not prove existence (Krawczyk's Brouwer
    # fixed-point argument needs the linearisation image), so the
    # composition is mandatory for certification.
    return contract(Krawczyk, f, derivative, Xw)
end

_bn_update(y::StaticArray, x, i) = Base.setindex(y, x, i)
_bn_update(y, x, i) = (y[i] = x; y)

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

    return Root(NX, :unknown)
end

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