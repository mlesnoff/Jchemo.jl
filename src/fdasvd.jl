"""
    fdasvd(; kwargs...)
    fdasvd(X, y, weights; kwargs...)
    fdasvd!(X::Matrix, y, weights; kwargs...)
Factorial discriminant analysis (FDA).
* `X` : X-data (n, p).
* `y` : y-data (n) (class membership).
* `weights` : Weights (n) of the observations. Must be of type `ProbabilityWeights` (see e.g., function `pweight`).
Keyword arguments:
* `nlv` : Nb. of discriminant components.
* `lb` : Ridge regularization parameter "lambda". Can be used when `X` has collinearities. 
* `prior` : Type of prior probabilities for class membership. Possible values are: `:unif` (uniform), 
    `:prop` (proportional), or a vector (of length equal to the number of classes) giving the prior weight for each class 
    (in case of vector, it must be sorted in the same order as `mlev(y)`).
* `scalx` : Symbol defining the column scaling of `X`. Possible values are: `:none` (default), 
    `:std` (uncorrected STD), `:prt` (Pareto), and `:mad` (MAD).

FDA by a weighted SVD factorization of the matrix of the class centers (after spherical transformaton). The function 
gives the same results as function `fda`.

See function `fda` for details and examples.
""" 
fdasvd(; kwargs...) = JchemoModel(fdasvd, nothing, kwargs)

function fdasvd(X, y; kwargs...)
    X = ensure_mat(X)
    y = ensure_vec(y)
    Q = eltype(X)
    prior = recovkw(ParFda{Q}, kwargs).par.prior
    weights = pweightcla(Q, y; prior)
    fdasvd(X, y, weights; kwargs...)
end

fdasvd(X::AbstractMatrix{Q}, y::AbstractVector{String}, weights::ProbabilityWeights{Q}; 
    kwargs...) where {Q<:Float} = fdasvd!(copy(ensure_mat(X)), y, weights; kwargs...)

function fdasvd!(X::AbstractMatrix{Q}, y::AbstractVector{String}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float}
    par = recovkw(ParFda{Q}, kwargs).par
    @assert par.lb >= 0 "Argument 'lb' must ∈ [0, Inf[."
    n, p = size(X)
    # Centering and scaling
    csx = cscale(X, weights; centrx = :mean, scalx = par.scalx)
    transf!(csx, X)
    # End
    resW = matW(X, y, weights)
    ni = resW.ni
    lev = resW.lev
    nlev = length(lev)
    nlv = min(n, p, nlev - 1, par.nlv)
    par.nlv = nlv
    priors = aggsumv(weights.values, y).val  # output not used, only for information 
    resW.W .*= n / (n - nlev)
    # Regularization
    if par.lb > 0
        resW.W .+= par.lb .* I(p)    # @. does not work with I
    end
    # End
    ct = similar(X, nlev, p)
    @inbounds for i in eachindex(lev)
        s = findall(y .== lev[i]) 
        ct[i, :] = colmean(vrow(X, s), pweight(weights.values[s]))
    end
    F = cholesky(Hermitian(resW.W))
    Zct = ct / F.U
    nlv = min(par.nlv, n, p, nlev - 1)
    zweights = pweight(Q.(ni))
    fitm = pcasvd(Zct, zweights; nlv, scalx = :none)
    Pz = fitm.V
    Tcenters = Zct * Pz
    eig = (fitm.sv).^2 
    sstot = sum(eig)
    V = F.U \ Pz[:, 1:nlv]
    T = X * V
    Tcenters = ct * V
    Fda(T, V, Tcenters, eig, sstot, resW.W, ni, priors, lev, csx, weights, par)
end


