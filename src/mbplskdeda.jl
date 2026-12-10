"""
    mbplskdeda(; kwargs...)
    mbplskdeda(Xbl, y; kwargs...)
    mbplskdeda(Xbl::Vector{AbstractMatrix{Q}}, y::AbstractVector{String}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
Multiblock PLS-KDEDA.
* `Xbl` : List of blocks (vector of matrices) of X-data. For instance, output of function `mblock` from data (n, p).  
* `y` : Univariate class membership (n). Must be a vector of `String`.
* `weights` : Weights (n) of the observations. Must be of type `ProbabilityWeights` (see e.g., function `pweight`).
Keyword arguments:
* `nlv` : Nb. latent variables (LVs; = scores) to compute.
* `prior` : Type of prior probabilities for class membership. Possible values are: `:prop` (proportionnal), 
    `:unif` (uniform), or a vector (of length equal to the number of classes) giving the prior weight for each class 
    (in case of vector, it must be sorted in the same order as `mlev(y)`).
* Keyword arguments of function `dmkern` (bandwidth definition) can also be specified here.
* `scalx` : Symbol, or a vector of symbols (of length equal to the number of blocks), defining
    the column scaling in each block (before the block scaling). Possible values are: `:none` (default), 
    `:std` (uncorrected STD), `:prt` (Pareto), and `:mad` (MAD). If not a vector, the same value
    is applied to each block.
* `bscal` : Type of block scaling. See function `blockscal` for possible values.
    The block scales are computed after the column centering, and eventual scaling, in each block.

Same as function `mbplsqda` except that the class densities are estimated from `dmkern` instead of `dmnorm`.

See function `mbplslda` for examples.

""" 
mbplskdeda(; kwargs...) = JchemoModel(mbplskdeda, nothing, kwargs)

function mbplskdeda(Xbl, y; kwargs...)
    Xbl = ensure_mat.(Xbl)
    y = ensure_vec(y)
    Q = eltype(Xbl[1])
    prior = recovkw(ParMbplskdeda{Q}, kwargs).par.prior
    weights = pweightcla(Q, y; prior)
    mbplskdeda(Xbl, y, weights; kwargs...)
end

function mbplskdeda(Xbl::Vector{AbstractMatrix{Q}}, y::AbstractVector{String}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
    par = recovkw(ParMbplskdeda{Q}, kwargs).par
    @assert par.nlv >= 1 "Argument 'nlv' must be in >= 1"   
    res = dummy(Q, y)
    ni = tab(y).n
    priors = aggsumv(weights.values, y).val  # output not used, only for information
    fitm_emb = mbplsr(Xbl, res.Y, weights; kwargs...)
    fitm_da = list(Kdeda, par.nlv)
    par.nlv = fitm_emb.par.nlv
    @inbounds for i in eachindex(fitm_da)
        fitm_da[i] = kdeda(vcol(fitm_emb.fitm.T, 1:i), y, weights; kwargs...)
    end
    Mbplsprobda(fitm_emb, fitm_da, ni, priors, res.lev, par)
end

