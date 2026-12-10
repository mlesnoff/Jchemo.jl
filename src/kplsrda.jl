"""
    kplsrda(; kwargs...)
    kplsrda(X, y; kwargs...)
    kplsrda(X::AbstractMatrix{Q}, y::AbstractVector{String}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float}
Discrimination by kernel partial least squares regression (KPLSR-DA).
* `X` : X-data (n, p).
* `y` : Univariate class membership (n). Must be a vector of `String`.
* `weights` : Weights (n) of the observations. Must be of type `ProbabilityWeights` (see e.g., function `pweight`). 
Keyword arguments: 
* `nlv` : Nb. latent variables (LVs) to compute.
* `kern` : Type of kernel used to compute the Gram matrices. Possible values are `:rbf` (default), and `:pol`. 
    See functions `krbf` and `kpol`, respectively, for their keyword arguments.
* `prior` : Type of prior probabilities for class membership. Possible values are: `:prop` (proportionnal), 
    `:unif` (uniform), or a vector (of length equal to the number of classes) giving the prior weight for each class 
    (in case of vector, it must be sorted in the same order as `mlev(y)`).
* `scalx` : Symbol defining the column scaling of `X`. Possible values are: `:none` (default), 
    `:std` (uncorrected STD), `:prt` (Pareto), and `:mad` (MAD).

Same as function `plsrda` (PLSR-DA) except that a kernel PLSR (function `kplsr`), instead of a PLSR (function `plskern`), 
is run on the Y-dummy table. 

# Examples
```julia
using Jchemo, JchemoData, JLD2
path_jdat = dirname(dirname(pathof(JchemoData)))
db = joinpath(path_jdat, "data/forages2.jld2")
@load db dat
@names dat
X = dat.X
Y = dat.Y
n = nro(X) 
s = Bool.(Y.test)
Xtrain = rmrow(X, s)
ytrain = rmrow(Y.typ, s)
Xtest = X[s, :]
ytest = Y.typ[s]
ntrain = nro(Xtrain)
ntest = nro(Xtest)
(ntot = n, ntrain, ntest)
tab(ytrain)
tab(ytest)

nlv = 15
kern = :rbf ; gamma = .001 
scalx = :std
model = kplsrda(; nlv, kern, gamma, scalx) 
fit!(model, Xtrain, ytrain)
@names model
@names fitm = model.fitm 
typeof(fitm)
@names fitm
typeof(fitm.fitm_emb) 
@names fitm.fitm_emb

fitm.lev
fitm.ni

@head transf(model, Xtrain)
@head fitm.fitm_emb.T

@head transf(model, Xtest)
@head transf(model, Xtest, 3)

res = predict(model, Xtest) ;
@names res
@head res.posterior
@head res.pred
errp(res.pred, ytest)
conf(res.pred, ytest).cnt

predict(model, Xtest, 1:2).pred
```
""" 
kplsrda(; kwargs...) = JchemoModel(kplsrda, nothing, kwargs)

function kplsrda(X, y; kwargs...)
    X = ensure_mat(X)
    y = ensure_vec(y)
    Q = eltype(X)
    prior = recovkw(ParMlrda{Q}, kwargs).par.prior
    weights = pweightcla(Q, y; prior)
    kplsrda(X, y, weights; kwargs...)
end

function kplsrda(X::AbstractMatrix{Q}, y::AbstractVector{String}, weights::ProbabilityWeights{Q}; kwargs...) where {Q<:Float}
    par = recovkw(ParKplsda{Q}, kwargs).par
    res = dummy(Q, y)
    ni = tab(y).n
    priors = aggsumv(weights.values, y).val  # output not used, only for information
    fitm_emb = kplsr(X, res.Y, weights; kwargs...)
    par.nlv = fitm_emb.par.nlv
    Plsrda(fitm_emb, ni, priors, res.lev, par)
end

