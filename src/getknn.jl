""" 
    getknn(Xtrain, X; metric::Symbol = :eucl, k::Int = 1)
Return the k nearest neighbors in `Xtrain` of each row of the query `X`.
* `Xtrain` : Training X-data.
* `X` : Query X-data.
Keyword arguments:
* `metric` : Type of distance used for the query. Possible values are `:eucl` (Euclidean), `:mah` (Mahalanobis), 
    `:cos` (cosine distance), `:sam` (spectral angular distance), `:cor` (correlation distance).
* `k` : Number of neighbors to return.

In addition to neighbors (`ind`), the function also returns the distances (`d`). 

The angular distances used in this function are scaled to [0, 1]. Consider two vectors x and y, theta the (unknown) 
angle between x and y in radiants, and costheta = cosinus(x, y). Then, costheta is computed as:
* costheta = x'y / (||x|| ||y||) 
and distances as (see script file 'distances.jl'):
* Cosine distance (x, y) = (1 - costheta) / 2                     
* Spectral angular distance (x, y) = acos(costheta) / pi    
* Correlation distance (x, y) = (1 - corr(x, y)) / 2  

Note: If x and y are centered, costheta = corr(x, y).

# Examples
```julia
using Jchemo
Xtrain = rand(5, 3)
X = rand(2, 3)
x = X[1:1, :]

k = 3
res = getknn(Xtrain, X; k)
res.ind  # indexes
res.d    # distances

res = getknn(Xtrain, x; k)
res.ind

res = getknn(Xtrain, X; metric = :mah, k)
res.ind
```
""" 
function getknn(Xtrain, X; metric::Symbol = :eucl, k::Int = 1)
    @assert in(metric, [:eucl, :mah, :cos, :sam, :cor]) "Wrong value for argument 'metric'."
    Xtrain = ensure_mat(Xtrain)
    X = ensure_mat(X)
    n = nro(Xtrain)
    if k > n ; k = n ; end
    if metric === :eucl
        tree = NearestNeighbors.BruteTree(Xtrain', Distances.Euclidean())
    elseif metric === :mah
        # Ad'hoc since BruteTree(Xtrain', Mahalanobis(Sinv)) is very slow
        S = covm(Xtrain)
        if isposdef(S)
            U = cholesky!(Hermitian(S)).U
        else
            U = Diagonal(sqrt.(diag(S)))
        end        
        Xtrain = (U' \ Xtrain')'
        X = (U' \ X')'
        # Little faster but potentially less accurate:
        #if isposdef(S)
        #    Uinv = LinearAlgebra.inv!(cholesky!(Hermitian(S)).U)
        #    println(23)
        #else
        #    println(24)
        #    Uinv = Diagonal(1 ./ sqrt.(diag(S)))
        #end
        #Xtrain = Xtrain * Uinv
        #X = X * Uinv
        # End
        tree = NearestNeighbors.BruteTree(Xtrain', Distances.Euclidean())
    elseif metric === :cos
        tree = NearestNeighbors.BruteTree(Xtrain', Jchemo.CosDist())
    elseif metric === :sam
        tree = NearestNeighbors.BruteTree(Xtrain', Jchemo.SamDist())
    elseif metric === :cor
        tree = NearestNeighbors.BruteTree(Xtrain', Jchemo.CorDist())
    # Tentative (not still working)
    #elseif metric === :was
    #    tree = NearestNeighbors.BruteTree(Xtrain', Jchemo.WasDist())
    # End
    end
    # Manage cases NN '0.4' vs '1.0'
    # The actual version of Clustering.jl (used by Jchemo) blocks the update
    # of NN from 0.4.29 to 0.1.0 (the last has breaking changes). 
        # In 0.4: ind, d are Vectors of Vectors
        # In 1.0: ind, d are NearestNeighbors.VectorOfVectors
        # Type NearestNeighbors.VectorOfVectors is an AbstractVector: ind[i], d[i] are views    
    # Option NN 0.4 will be removed at the next version of Clustering.jl
    m = length(methods(NearestNeighbors.knn).ms)
    if m > 1       # ==> NN 0.4
        ind, d = NearestNeighbors.knn(tree, X', k, true)
    elseif m == 1  # ==> NN 1.0
        ind, d = NearestNeighbors.knn(tree, X', k)
        # Come back to types Vector{Vector}
        ind = collect.(ind)
        d = collect.(d)
    end
    # End       
    # Possible alternative for output 'ind' vould be: ind = reduce(hcat, ind)'
    (ind = ind, d)
end

# This 3-argument method only considers Mahalanobis metric, and uses a Cholesky matrix 
# U = Cholesky(S), where S is eventually computed from external (ie., not from Xtrain)
function getknn(Xtrain, X, U::UpperTriangular{Q, Matrix{Q}}; k::Int = 1) where{Q<:Float}
    Xtrain = ensure_mat(Xtrain)
    X = ensure_mat(X)
    n = nro(Xtrain)
    if k > n ; k = n ; end       
    Xtrain = (U' \ Xtrain')'
    X = (U' \ X')'
    # Little faster but potentially less accurate:
        #    Uinv = LinearAlgebra.inv!(U)
        #    Xtrain = Xtrain * Uinv
        #    X = X * Uinv
    # End
    tree = NearestNeighbors.BruteTree(Xtrain', Distances.Euclidean())
    # Manage cases NN '0.4' vs '1.0'
    # The actual version of Clustering.jl (used by Jchemo) blocks the update
    # of NN from 0.4.29 to 0.1.0 (the last has breaking changes). 
        # In 0.4: ind, d are Vectors of Vectors
        # In 1.0: ind, d are NearestNeighbors.VectorOfVectors
        # Type NearestNeighbors.VectorOfVectors is an AbstractVector: ind[i], d[i] are views    
    # Option NN 0.4 will be removed at the next version of Clustering.jl
    m = length(methods(NearestNeighbors.knn).ms)
    if m > 1       # ==> NN 0.4
        ind, d = NearestNeighbors.knn(tree, X', k, true)
    elseif m == 1  # ==> NN 1.0
        ind, d = NearestNeighbors.knn(tree, X', k)
        # Come back to types Vector{Vector}
        ind = collect.(ind)
        d = collect.(d)
    end
    # End       
    # Possible alternative for output 'ind' vould be: ind = reduce(hcat, ind)'
    (ind = ind, d)
end



