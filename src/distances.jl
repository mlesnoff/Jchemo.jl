"""
    eucl2(X::AbstMatVec{Q}, Y::AbstMatVec{Q}) where {Q<:Float}
Squared Euclidean distances between the rows of `X` and `Y`.
* `X` : Matrix (n, p) or vector (n).
* `Y` : Matrix (m, p) or vector (m).

The function returns a matrix (n, m) with:
* i, j = distance between row i of `X` and row j of `Y`.

# Examples
```julia
X = rand(5, 3)
Y = rand(2, 3)

eucl2(X, Y)

eucl2(X[1:1, :], Y[1:1, :])

eucl2(X[:, 1], Y[:, 1])

eucl2(vcol(X, 1), vcol(Y, 1))

eucl2(X[:, 1], [4.])

eucl2(vcol(X, 1), [4.])

```
"""
function eucl2(X::AbstMatVec{Q}, Y::AbstMatVec{Q}) where {Q<:Float}
    X = ensure_mat(X)
    Y = ensure_mat(Y)
    Distances.pairwise(SqEuclidean(), X', Y'; dims = 2)   # pairwise also exported by StatsBase
end

"""
    mah2chol(X::AbstMatVec{Q}, Y::AbstMatVec{Q}) where {Q<:Float}
    mah2chol(X::AbstMatVec{Q}, Y::AbstMatVec{Q}, U::UpperTriangular{Q, Matrix{Q}}) where {Q<:Float}
Mahalanobis Squared distances (with a Cholesky factorization) between the rows of `X` and `Y`.
* `X` : Matrix (n, p) or vector (n).
* `Y` : Matrix (m, p) or vector (m).
* `U` : Upper triangular matrix of a Cholesky factorization of a covariance matrix S. 
   If `U` is not given, U is computed from S equal to the uncorrected covariance matrix of `X`.

The function returns a matrix (n, m) with:
* i, j = distance between row i of `X` and row j of `Y`.

# Examples
```julia
using Jchemo, LinearAlgebra

X = rand(5, 3)
Y = rand(2, 3)

mah2chol(X, Y)
S = covm(X)
U = cholesky(Hermitian(S)).U 
mah2chol(X, Y, U)
mah2chol(X[1:1, :], Y[1:1, :], U)
mah2chol(X[1:1, :], Y[2:2, :], U)

mah2chol(X[:, 1], Y[:, 1])

mah2chol(vcol(X, 1), vcol(Y, 1))

mah2chol(X[:, 1], [4.])
(X[1, 1] - 4.)^2 / covm(X[:, 1])[1]

mah2chol(vcol(X, 1), [4.])
```
"""
function mah2chol(X::AbstMatVec{Q}, Y::AbstMatVec{Q}) where {Q<:Float}  
    S = covm(X)
    U = cholesky!(Hermitian(S)).U
    zX = (U' \ X')'
    zY = (U' \ Y')'
    eucl2(zX, zY)
end

function mah2chol(X::AbstMatVec{Q}, Y::AbstMatVec{Q}, U::UpperTriangular{Q, Matrix{Q}}) where {Q<:Float}
    zX = (U' \ X')'
    zY = (U' \ Y')'
    eucl2(zX, zY)
end

#### Angular and correlation distances (functions not exported)
# All the distances below are scaled to [0, 1]
# Usage:
# ```julia
# n = 1000
# x = rand(n)
# y = rand(n)
# Jchemo.SamDist()(x, y)
# ```julia
struct CosDist<:Distances.Metric end                      
(::CosDist)(x::AbstractVector{Q}, y::AbstractVector{Q}) where {Q<:Float} = Distances.CosineDist()(x, y) / 2
Distances.result_type(::CosDist, ::Type{Q}, ::Type{Q}) where {Q<:Float} = Q

struct SamDist<:Distances.Metric end
(::SamDist)(x::AbstractVector{Q}, y::AbstractVector{Q}) where {Q<:Float} = acos(1 - Distances.CosineDist()(x, y)) / pi
Distances.result_type(::SamDist, ::Type{Q}, ::Type{Q}) where {Q<:Float} = Q

struct CorDist<:Distances.Metric end                      
(::CorDist)(x::AbstractVector{Q}, y::AbstractVector{Q}) where {Q<:Float} = Distances.CorrDist()(x, y) / 2
Distances.result_type(::CorDist, ::Type{Q}, ::Type{Q}) where {Q<:Float} = Q

struct CorDist_b<:Distances.Metric end                            
(::CorDist_b)(x::AbstractVector{Q}, y::AbstractVector{Q}) where {Q<:Float} = (1 - corv(x, y)) / 2
Distances.result_type(::CorDist_b, ::Type{Q}, ::Type{Q}) where {Q<:Float} = Q

# Square-root correlation distance
# max is used since possible negative zeros (floating point issues)
struct sqrCorDist<:Distances.Metric end                                
(::sqrCorDist)(x::AbstractVector{Q}, y::AbstractVector{Q}) where {Q<:Float} = sqrt(max(0, Distances.CorrDist()(x, y)) / 2)  
Distances.result_type(::sqrCorDist, ::Type{Q}, ::Type{Q}) where {Q<:Float} = Q

# Tentative (will be modified)
function wass1d(x::AbstractVector{Q}, y::AbstractVector{Q}) where {Q<:Float}
    sum_x = sum(x)
    sum_y = sum(y)
    x_norm = x ./ sum_x
    y_norm = y ./ sum_y
    x_sorted = sort!(copy(x_norm))
    y_sorted = sort!(copy(y_norm))
    cum_x = zero(Q)
    cum_y = zero(Q)
    d = zero(Q)
    @inbounds for i in eachindex(x_sorted)
        cum_x += x_sorted[i]
        cum_y += y_sorted[i]
        d += abs(cum_x - cum_y)
    end
    d
end
struct WasDist<:Distances.Metric end                            
(::WasDist)(x::AbstractVector{Q}, y::AbstractVector{Q}) where {Q<:Float} = Jchemo.wass1d(x, y)
Distances.result_type(::WasDist, ::Type{Q}, ::Type{Q}) where {Q<:Float} = Q
# End



