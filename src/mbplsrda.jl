"""
    mbplsrda(; kwargs...)
    mbplsrda(Xbl, y; kwargs...)
    mbplsrda(Xbl::Vector{AbstractMatrix{Q}}, y::AbstractVector{String}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
Discrimination by multiblock partial least squares regression (MBPLSR-DA).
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

1) The training variable `y` (univariate class membership) is transformed to a dummy table (Ydummy) containing 
    nlev columns, where nlev is the number of classes present in `y`. Each column of Ydummy is a dummy (0/1) variable. 
2) Then, a multivariate MBPLSR (MBPLSR2) is run on the data {`X`, Ydummy}, returning predictions of the dummy variables 
    (= object `posterior` returned by function `predict`).  These predictions can be considered as unbounded estimates 
    (i.e. eventually outside of [0, 1]) of the class membership probabilities.
3) For a given observation, the final prediction is the class corresponding to the dummy variable for which 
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
#scalx = std
bscal = :none
#bscal = :frob
model = mbplsrda(; nlv, bscal, scalx)
fit!(model, Xbltrain, ytrain)
@names model
@names fitm = model.fitm 
typeof(fitm)
@names fitm

fitm.lev
fitm.ni

fitm_emb = fitm.fitm_emb ;
typeof(fitm_emb)
@names fitm_emb 

@head transf(model, Xbltrain)
@head fitm_emb.fitm.T

@head transf(model, Xbltest)
@head transf(model, Xbltest, 3)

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
mbplsrda(; kwargs...) = JchemoModel(mbplsrda, nothing, kwargs)

function mbplsrda(Xbl, y; kwargs...)
    Xbl = ensure_mat.(Xbl)
    y = ensure_vec(y)
    Q = eltype(Xbl[1])
    prior = recovkw(ParMbplsda{Q}, kwargs).par.prior
    weights = pweightcla(Q, y; prior)
    mbplsrda(Xbl, y, weights; kwargs...)
end

function mbplsrda(Xbl::Vector{AbstractMatrix{Q}}, y::AbstractVector{String}, weights::ProbabilityWeights{Q}; 
        kwargs...) where {Q<:Float}
    par = recovkw(ParMbplsda{Q}, kwargs).par
    res = dummy(Q, y)
    ni = tab(y).n
    priors = aggsumv(weights.values, y).val  # output not used, only for information
    fitm_emb = mbplsr(Xbl, res.Y, weights; kwargs...)
    par.nlv = fitm_emb.par.nlv
    Mbplsrda(fitm_emb, ni, priors, res.lev, par)
end

""" 
    transf(object::Union{Mbplsrda, Mbplsprobda}, Xbl)
    transf(object::Union{Mbplsrda, Mbplsprobda}, Xbl, nlv::Int)
Compute latent variables (LVs; = scores) from a fitted model.
* `object` : The fitted model.
* `Xbl` : A list of blocks (vector of matrices) of X-data for which LVs are computed.
* `nlv` : Nb. LVs to compute.
""" 
transf(object::Union{Mbplsrda, Mbplsprobda}, Xbl) = transf(object.fitm_emb, Xbl)

transf(object::Union{Mbplsrda, Mbplsprobda}, Xbl, nlv::Int) = transf(object.fitm_emb, Xbl, nlv)

"""
    predict(object::Mbplsrda, Xbl)
    predict(object::Mbplsrda, Xbl, nlv::Union{Int, AbstractVector{Int}})
Compute Y-predictions from a fitted model.
* `object` : The fitted model.
* `Xbl` : A list of blocks (vector of matrices) of X-data for which predictions are computed.
* `nlv` : Nb. LVs, or collection of nb. LVs, to consider. 
""" 
function predict(object::Mbplsrda, Xbl)
    m = nro(Xbl[1])
    res = predict(object.fitm_emb, Xbl)
    v =  mapslices(argmax, res.pred; dims = 2)  # if equal, argmax takes the first
    pred = reshape(recod_indbylev(vec(v), object.lev), m, 1)
    (pred = pred, posterior = res.pred, nlv = res.nlv)
end

function predict(object::Mbplsrda, Xbl, nlv::Union{Int, AbstractVector{Int}})
    m = nro(Xbl[1])
    Qy = eltype(object.lev)
    res = predict(object.fitm_emb, Xbl, nlv)
    nlv = res.nlv
    le_nlv = length(nlv)
    pred = list(Matrix{Qy}, le_nlv)
    @inbounds for i in eachindex(nlv)
        v =  mapslices(argmax, res.pred[i]; dims = 2)  # if equal, argmax takes the first
        pred[i] = reshape(recod_indbylev(vec(v), object.lev), m, 1)
    end 
    (pred = pred, posterior = res.pred, nlv)
end


