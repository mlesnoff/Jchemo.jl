"""
    mbplslda(; kwargs...)
    mbplslda(Xbl, y; kwargs...)
    mbplslda(Xbl::Vector{AbstractMatrix{Q}}, y::AbstractVector{String}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
Multiblock PLS-LDA.
* `Xbl` : List of blocks (vector of matrices) of X-data. For instance, output of function `mblock` from data (n, p).  
* `y` : Univariate class membership (n). Must be a vector of `String`.
* `weights` : Weights (n) of the observations. Must be of type `ProbabilityWeights` (see e.g., function `pweight`).
Keyword arguments:
* `nlv` : Nb. latent variables (LVs; = scores) to compute.
* `prior` : Type of prior probabilities for class membership. Possible values are: `:prop` (proportionnal), 
    `:unif` (uniform), or a vector (of length equal to the number of classes) giving the prior weight for each class 
    (in case of vector, it must be sorted in the same order as `mlev(y)`).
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
2) A multivariate MBPLSR (MBPLSR2) is run on the data {`X`, Ydummy}, returning 
    a score matrix `T`.
3) A LDA is done on {`T`, `y`}, returning estimates of posterior probabilities
    (∊ [0, 1]) of class membership.
4) For a given observation, the final prediction is the class corresponding to the dummy variable for which 
    the probability estimate is the highest.

The low-level function method (i.e. having argument `weights`) requires to set as input a vector of observation 
weights. In that case, argument `prior` has no effect: the class prior probabilities (output `priors`) are always 
computed by summing the observation weights by class.

In the high-level methods (no argument `weights`), argument `prior` defines how are preliminary computed the 
observation weights (see function `pweightcla`) that are then given as input in the hidden low level method.

**Note:** For highly unbalanced classes, it may be recommended to define equal class weights ('prior = :unif'),
and to use a performance score such as `merrp`, instead of `errp`.

# Examples
```julia
using Jchemo, JLD2, JchemoData
path_jdat = dirname(dirname(pathof(JchemoData)))
db = joinpath(path_jdat, "data/forages2.jld2")
@load db dat
@names dat
X = dat.X
Y = dat.Y
tab(Y.typ)
s = Bool.(Y.test)
Xtrain = rmrow(X, s)
ytrain = rmrow(Y.typ, s)
Xtest = X[s, :]
ytest = Y.typ[s]
ntrain = nro(Xtrain)
ntest = nro(Xtest)
ntot = ntrain + ntest
(ntot = ntot, ntrain, ntest)
wlst = names(X)
wl = parse.(Float64, wlst)
#plotsp(X, wl; nsamp = 20).f
##
listbl = [1:350, 351:700]
Xbltrain = mblock(Xtrain, listbl)
Xbltest = mblock(Xtest, listbl) 

nlv = 15
scalx = :none
#scalx = :std
#scalx = [:none, :std]
bscal = :none
#bscal = :frob
model = mbplslda(; nlv, bscal, scalx)
#model = mbplsqda(; nlv, bscal, alpha = .5, scalx)
#model = mbplskdeda(; nlv, bscal, prior = :unif, scalx)
fit!(model, Xbltrain, ytrain)
@names model
fitm = model.fitm ;
typeof(fitm)
@names fitm

fitm.lev
fitm.ni
fitm.priors

fitm_emb = fitm.fitm_emb ;
typeof(fitm_emb)
@names fitm_emb 

@head transf(model, Xbltrain)
@head fitm_emb.fitm.T

@head transf(model, Xbltest)
@head transf(model, Xbltest, 3)

fitm_da = fitm.fitm_da ;
typeof(fitm_da)

res = predict(model, Xbltest) ;
@names res
@head res.posterior
@head res.pred
errp(res.pred, ytest)
conf(res.pred, ytest).cnt

predict(model, Xbltest, 1:2).pred

summary(fitm_emb, Xbltrain)
```
""" 
mbplslda(; kwargs...) = JchemoModel(mbplslda, nothing, kwargs)

function mbplslda(Xbl, y; kwargs...)
    Xbl = ensure_mat.(Xbl)
    y = ensure_vec(y)
    Q = eltype(Xbl[1])
    prior = recovkw(ParMbplsda{Q}, kwargs).par.prior
    weights = pweightcla(Q, y; prior)
    mbplslda(Xbl, y, weights; kwargs...)
end

function mbplslda(Xbl::Vector{AbstractMatrix{Q}}, y::AbstractVector{String}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
    par = recovkw(ParMbplsda{Q}, kwargs).par
    @assert par.nlv >= 1 "Argument 'nlv' must be in >= 1"   
    res = dummy(Q, y)
    ni = tab(y).n
    priors = aggsumv(weights.values, y).val  # output not used, only for information
    fitm_emb = mbplsr(Xbl, res.Y, weights; kwargs...)
    par.nlv = fitm_emb.par.nlv
    fitm_da = list(Lda, par.nlv)
    @inbounds for i in eachindex(fitm_da)
        fitm_da[i] = lda(vcol(fitm_emb.fitm.T, 1:i), y, weights; kwargs...)
    end
    Mbplsprobda(fitm_emb, fitm_da, ni, priors, res.lev, par) 
end

"""
    predict(object::Mbplsprobda, Xbl)
    predict(object::Mbplsprobda, Xbl, nlv::Union{Int, AbstractVector{Int}})
Compute Y-predictions from a fitted model.
* `object` : The fitted model.
* `Xbl` : A list of blocks (vector of matrices) of X-data for which predictions are computed.
* `nlv` : Nb. LVs, or collection of nb. LVs, to consider. 
""" 
function predict(object::Mbplsprobda, Xbl)
    T = transf(object.fitm_emb, Xbl)
    res = predict(object.fitm_da[end], T)
    (pred = res.pred, posterior = res.posterior, nlv = nco(T))
end

function predict(object::Mbplsprobda, Xbl, nlv::Union{Int, AbstractVector{Int}})
    Q = eltype(Xbl[1][1, 1])
    Qy = eltype(object.lev)
    m = nro(Xbl[1])
    a = object.par.nlv
    if isa(nlv, Int)
        nlv = max(1, min(nlv, a))
    else
        nlv = max(1, min(minimum(nlv), a)):min(maximum(nlv), a)
    end
    le_nlv = length(nlv)
    T = transf(object.fitm_emb, Xbl)
    pred = list(Matrix{Qy}, le_nlv)
    posterior = list(Matrix{Q}, le_nlv)
    @inbounds for i in eachindex(nlv)
        znlv = nlv[i]
        res = predict(object.fitm_da[znlv], vcol(T, 1:znlv))
        pred[i] = res.pred 
        posterior[i] = res.posterior
    end 
    (pred = pred, posterior, nlv)
end

