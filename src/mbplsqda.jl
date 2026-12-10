"""
    mbplsqda(; kwargs...)
    mbplsqda(Xbl, y; kwargs...)
    mbplsqda(Xbl::Vector{AbstractMatrix{Q}}, y::AbstractVector{String}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
Multiblock PLS-QDA.
* `Xbl` : List of blocks (vector of matrices) of X-data. For instance, output of function `mblock` from data (n, p).  
* `y` : Univariate class membership (n). Must be a vector of `String`.
* `weights` : Weights (n) of the observations. Must be of type `ProbabilityWeights` (see e.g., function `pweight`).
Keyword arguments:
* `nlv` : Nb. latent variables (LVs; = scores) to compute.
* `prior` : Type of prior probabilities for class membership. Possible values are: `:prop` (proportionnal), 
    `:unif` (uniform), or a vector (of length equal to the number of classes) giving the prior weight for each class 
    (in case of vector, it must be sorted in the same order as `mlev(y)`).
* `alpha` : Scalar (∈ [0, 1]) defining the continuum between QDA (`alpha = 0`) and LDA (`alpha = 1`).
* `scalx` : Symbol, or a vector of symbols (of length equal to the number of blocks), defining
    the column scaling in each block (before the block scaling). Possible values are: `:none` (default), 
    `:std` (uncorrected STD), `:prt` (Pareto), and `:mad` (MAD). If not a vector, the same value
    is applied to each block.
* `bscal` : Type of block scaling. See function `blockscal` for possible values.
    The block scales are computed after the column centering, and eventual scaling, in each block.

The approach is as follows:

1) The training variable `y` (univariate class membership) is transformed to a dummy table (Ydummy) 
    containing nlev columns, where nlev is the number of classes present in `y`. Each column of 
    Ydummy is a dummy (0/1) variable. 
2) A multivariate MBPLSR (MBPLSR2) is run on the data {`X`, Ydummy}, returning a score matrix `T`.
3) A QDA (possibly with continuum) is done on {`T`, `y`}, returning estimates of posterior probabilities (∊ [0, 1]) of 
    class membership.
4) For a given observation, the final prediction is the class corresponding to the dummy variable for which 
    the probability estimate is the highest.

The low-level function method (i.e. having argument `weights`) requires to set as input a vector of observation 
weights. In that case, argument `prior` has no effect: the class prior probabilities (output `priors`) are always 
computed by summing the observation weights by class.

In the high-level methods (no argument `weights`), argument `prior` defines how are preliminary computed the 
observation weights (see function `pweightcla`) that are then given as input in the hidden low level method.

**Note:** For highly unbalanced classes, it may be recommended to define equal class weights ('prior = :unif'),
and to use a performance score such as `merrp`, instead of `errp`.

See function `mbplslda` for examples.

""" 
mbplsqda(; kwargs...) = JchemoModel(mbplsqda, nothing, kwargs)

function mbplsqda(Xbl, y; kwargs...)
    Xbl = ensure_mat.(Xbl)
    y = ensure_vec(y)
    Q = eltype(Xbl[1])
    prior = recovkw(ParMbplsqda{Q}, kwargs).par.prior
    weights = pweightcla(Q, y; prior)
    mbplsqda(Xbl, y, weights; kwargs...)
end

function mbplsqda(Xbl::Vector{AbstractMatrix{Q}}, y::AbstractVector{String}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
    par = recovkw(ParMbplsqda{Q}, kwargs).par
    @assert par.nlv >= 1 "Argument 'nlv' must be in >= 1"   
    res = dummy(Q, y)
    ni = tab(y).n
    priors = aggsumv(weights.values, y).val  # output not used, only for information
    fitm_emb = mbplsr(Xbl, res.Y, weights; kwargs...)
    par.nlv = fitm_emb.par.nlv
    fitm_da = list(Qda, par.nlv)
    @inbounds for i in eachindex(fitm_da)
        fitm_da[i] = qda(vcol(fitm_emb.fitm.T, 1:i), y, weights; kwargs...)
    end
    Mbplsprobda(fitm_emb, fitm_da, ni, priors, res.lev, par)
end

