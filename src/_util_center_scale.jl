"""
    fcenter(X, v) 
    fcenter!(X::Union{AbstMatVec{Q}, AbstMatVec{Union{Missing, Q}}}, v::AbstractVector{Q}) where {Q<:Float}
Center each column of a matrix.
* `X` : Data (n, p).
* `v` : Centering vector (p).

# examples
```julia
using Jchemo

n, p = 5, 6
X = rand(n, p)
xcenters = colmean(X)
fcenter(X, xcenters)
```
""" 
function fcenter(X, v) 
    zX = copy(ensure_mat(X))
    fcenter!(zX, v)
    zX
end

function fcenter!(X::Union{AbstMatVec{Q}, AbstMatVec{Union{Missing, Q}}}, v::AbstractVector{Q}) where {Q<:Float}
    @inbounds for j in axes(X, 2), i in axes(X, 1)
        X[i, j] -= v[j]
    end  
end

"""
    fscale(X, v)
    fscale!(X::Union{AbstMatVec{Q}, AbstMatVec{Union{Missing, Q}}}, v::AbstractVector{Q}) where {Q<:Float}
Scale each column of a matrix.
* `X` : Data (n, p).
* `v` : Scaling vector (p).

# Examples
```julia
using Jchemo

X = rand(5, 2) 
fscale(X, colstd(X))
```
""" 
function fscale(X, v) 
    zX = copy(ensure_mat(X))
    fscale!(zX, v)
    zX
end

function fscale!(X::Union{AbstMatVec{Q}, AbstMatVec{Union{Missing, Q}}}, v::AbstractVector{Q}) where {Q<:Float}
    @inbounds for j in axes(X, 2), i in axes(X, 1)
        X[i, j] /= v[j]
    end 
end

"""
    fcscale(X, u, v)
    fcscale!(X::Union{AbstMatVec{Q}, AbstMatVec{Union{Missing, Q}}}, u::AbstractVector{Q}, v::AbstractVector{Q}) where {Q<:Float}
Center and scale each column of a matrix.
* `X` : Data (n, p).
* `u` : Centering vector (p).
* `v` : Scaling vector (p).

# examples
```julia
using Jchemo

n, p = 5, 6
X = rand(n, p)
xcenters = colmean(X)
xscales = colstd(X)
fcscale(X, xcenters, xscales)
```
""" 
function fcscale(X, u, v) 
    zX = copy(ensure_mat(X))
    fcscale!(zX, u, v)
    zX
end

function fcscale!(X::Union{AbstMatVec{Q}, AbstMatVec{Union{Missing, Q}}}, u::AbstractVector{Q}, v::AbstractVector{Q}) where {Q<:Float}
    @inbounds for j in axes(X, 2), i in axes(X, 1)
        X[i, j] = (X[i, j] - u[j]) / v[j]
    end  
end



