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
    HansenSengupta <: AbstractContractor

Hansen–Sengupta contractor: an interval Gauss–Seidel sweep on the
preconditioned Newton system `M y = −C f(c)` with `M = C F'(X)`,
`y = X − c`, `c = mid(X)`, `C ≈ inv(F'(c))`.  Each row `i` contracts
`y_i` using already-contracted `y_j` (`j < i`), which is tighter than
`Krawczyk`'s single matrix–vector product at identical primitive
cost (one interval Jacobian, one midpoint-Jacobian inverse).

In 1-D Hansen–Sengupta coincides with `Krawczyk`; the scalar method
forwards.

References
----------
Hansen, E. R. & Sengupta, S. (1981). *Bounding solutions of systems
of equations using interval analysis*. BIT 21, 203–211.
Kearfott, R. B. (1996). *Rigorous Global Search: Continuous Problems*.
Kluwer.
"""
struct HansenSengupta <: AbstractContractor end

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

# Scalar case coincides with Krawczyk.
contract(::Type{HansenSengupta}, f, derivative, X::Interval) =
    contract(Krawczyk, f, derivative, X)

function contract(::Type{HansenSengupta}, f, derivative, X::AbstractVector)
    J = derivative(X)
    any(xx -> decoration(xx) == trv, J) && return interval(-Inf, Inf, trv)

    m  = mid.(X)
    dm = derivative(m)
    det(dm) == 0 && return interval(-Inf, Inf, trv)

    C  = interval.(inv(dm))
    mm = interval.(m)

    M = C * J                    # interval n×n
    r = -(C * f(mm))             # interval n-vector (right-hand side)
    d = X .- mm                  # current enclosure of y = x − c

    # Interval Gauss–Seidel sweep on `M y = r`.  Row i uses the
    # already-updated y_j for j < i (this is what separates HS from
    # Krawczyk's single matrix–vector).  When M_ii contains zero,
    # extended interval division would split y_i into two disjoint
    # pieces; we skip the update in that case and rely on the outer
    # branch-and-prune to bisect.
    #
    # We deliberately do *not* intersect y_i with d_i in-loop: doing
    # so produces a `_trv` decoration in `IntervalArithmetic` when the
    # intersection is thin, which the outer framework interprets as
    # "contractor failed, force bisection" and defeats uniqueness
    # certification on tight boxes.  The outer framework intersects
    # the returned HS image with X at the boundary, so in-loop
    # intersection is redundant anyway.
    #
    # `_hs_update` dispatches on the input type so the loop works for
    # both mutable `Vector` (in-place `setindex!`) and immutable
    # `SVector` (`Base.setindex` rebind).
    y = d isa StaticArray ? d : copy(d)
    for i in eachindex(X)
        s = zero(M[1,1])
        for j in eachindex(X)
            j == i && continue
            s += M[i,j] * y[j]
        end
        Mii = M[i,i]
        if !in_interval(0.0, Mii)
            y = _hs_update(y, (r[i] - s) / Mii, i)
        end
    end

    return mm .+ y
end

_hs_update(y::StaticArray, x, i) = Base.setindex(y, x, i)
_hs_update(y, x, i) = (y[i] = x; y)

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